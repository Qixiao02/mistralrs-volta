//! NVLink P2P `push_allreduce` routing and SM70 `mma.m8n8k4` + fused norm/residual fast path for DFlash2.

use candle_core::{DType, Result, Tensor};

use super::{weights::DrafterWeights, HIDDEN};

pub(super) const PUSH_AR_MAX_ROWS: usize = 32;

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn uses_v100_push(w: &DrafterWeights, rows: usize) -> bool {
    w.tp.world > 1 && rows > 0 && rows <= PUSH_AR_MAX_ROWS && w.has_v100_push()
}

/// Reduces `[rows, HIDDEN]` across TP ranks via 1-shot NVLink `v100_push_allreduce` (`rows <= 32`, graph-safe).
pub(super) fn push_reduce_hidden(w: &DrafterWeights, xs: &Tensor) -> Result<Tensor> {
    push_reduce_hidden_to(w, xs, xs.dtype())
}

pub(super) fn push_reduce_hidden_to(
    w: &DrafterWeights,
    xs: &Tensor,
    out_dtype: DType,
) -> Result<Tensor> {
    let (rows, cols) = xs.dims2()?;
    if cols != HIDDEN {
        candle_core::bail!(
            "drafter push_reduce_hidden expects width {HIDDEN}, got [{rows}, {cols}]"
        );
    }
    if w.tp.world == 1 {
        return if xs.dtype() == out_dtype {
            Ok(xs.clone())
        } else {
            xs.to_dtype(out_dtype)
        };
    }
    let xs = if rows <= PUSH_AR_MAX_ROWS && !xs.is_contiguous() {
        xs.contiguous()?
    } else {
        xs.clone()
    };
    w.all_reduce_to(&xs, out_dtype)
}

#[cfg(feature = "v100")]
mod v100_exec {
    use candle_core::{DType, Result, Tensor};

    use crate::v100::glm5_drafter::{
        self as kernels, BlockAttnInputs, ConvAddNormInputs, ConvSide, LINEAR_MAX_ROWS,
    };

    use super::{
        super::{
            config::HEAD_DIM,
            kv::{LayerRing, RING_ROWS},
            weights::{DrafterLinear, DrafterWeights},
            DrafterPrecision,
        },
        push_reduce_hidden,
    };

    pub(in super::super) const FAST_BLOCK_MAX_ROWS: usize = LINEAR_MAX_ROWS;

    pub(in super::super) struct FastContextArgs<'a> {
        pub eps: f32,
        pub w: &'a DrafterWeights,
        pub rings: &'a [LayerRing],
        pub taps: &'a Tensor,
        pub pos_first: &'a Tensor,
    }

    pub(in super::super) struct FastBlockArgs<'a> {
        pub eps: f32,
        pub w: &'a DrafterWeights,
        pub rings: &'a [LayerRing],
        pub r: &'a Tensor,
        pub pos_first: &'a Tensor,
        pub ctx_len: &'a Tensor,
    }

    /// Runs `1..=16` rows on SM70 `mma.m8n8k4` Tensor Cores, chunking W8-only weights or using GEMM above 16 rows.
    pub(in super::super) fn tc_linear(
        w: &DrafterLinear,
        x: &Tensor,
        row_scale: Option<&Tensor>,
        out_dtype: DType,
    ) -> Result<Tensor> {
        let rows = x.dim(0)?;
        if rows <= FAST_BLOCK_MAX_ROWS {
            let x = if matches!(x.dtype(), DType::F16 | DType::F32) {
                x.contiguous()?
            } else {
                x.to_dtype(DType::F16)?.contiguous()?
            };
            return w.linear_m8(&x, 1.0, row_scale, out_dtype);
        }
        if !w.has_dense() {
            let x = if matches!(x.dtype(), DType::F16 | DType::F32) {
                x.contiguous()?
            } else {
                x.to_dtype(DType::F16)?.contiguous()?
            };
            let mut parts = Vec::with_capacity(rows.div_ceil(FAST_BLOCK_MAX_ROWS));
            for start in (0..rows).step_by(FAST_BLOCK_MAX_ROWS) {
                let len = FAST_BLOCK_MAX_ROWS.min(rows - start);
                let xc = x.narrow(0, start, len)?.contiguous()?;
                let rsc = match row_scale {
                    Some(s) => Some(s.narrow(0, start, len)?.contiguous()?),
                    None => None,
                };
                parts.push(w.linear_m8(&xc, 1.0, rsc.as_ref(), out_dtype)?);
            }
            return Tensor::cat(&parts, 0);
        }
        let x_f16 = if x.dtype() == DType::F16 {
            x.contiguous()?
        } else {
            x.to_dtype(DType::F16)?.contiguous()?
        };
        let mut out = w.forward_dense(&DrafterPrecision::F16Scaled.gemm_in(&x_f16)?)?;
        if let Some(s) = row_scale {
            out = out.broadcast_mul(&s.to_dtype(DType::F32)?.reshape((rows, 1))?)?;
        }
        if out.dtype() != out_dtype {
            out = out.to_dtype(out_dtype)?;
        }
        Ok(out)
    }

    pub(in super::super) fn context_rows_v100(args: FastContextArgs<'_>) -> Result<()> {
        let tp = args.w.tp;
        let local_taps = if tp.world > 1 {
            args.taps
                .narrow(1, tp.rank * tp.tap_width, tp.tap_width)?
                .contiguous()?
        } else {
            args.taps.contiguous()?
        };
        let fc_local = tc_linear(&args.w.fc, &local_taps, None, DType::F32)?;
        let ctx = push_reduce_hidden(args.w, &fc_local)?;
        let cn = kernels::rms_norm(&ctx.contiguous()?, &args.w.hidden_norm, args.eps)?;
        for (layer, ring) in args.w.layers.iter().zip(args.rings) {
            let kv = tc_linear(&layer.kv, &cn, None, DType::F32)?;
            let ring_k = ring.k.reshape((RING_ROWS, tp.kv_heads, HEAD_DIM))?;
            let ring_v = ring.v.reshape((RING_ROWS, tp.kv_heads, HEAD_DIM))?;
            kernels::kv_store_packed(
                &kv.contiguous()?,
                &layer.k_norm,
                &ring_k,
                &ring_v,
                args.pos_first,
                args.eps,
            )?;
        }
        Ok(())
    }

    pub(in super::super) fn block_rows_v100(args: FastBlockArgs<'_>) -> Result<Option<Tensor>> {
        let rows = args.r.dim(0)?;
        if !(1..=FAST_BLOCK_MAX_ROWS).contains(&rows) {
            return Ok(None);
        }
        let tp = args.w.tp;
        let r = args.r.contiguous()?;
        let mut x_norm = kernels::rms_norm(&r, &args.w.layers[0].input_norm, args.eps)?;
        let num_layers = args.w.layers.len();
        for (l, (layer, ring)) in args.w.layers.iter().zip(args.rings).enumerate() {
            let coeff = tc_linear(&layer.attn_conv.proj, &x_norm, None, DType::F32)?;
            let x_pre = kernels::dyn_conv(
                &x_norm,
                &coeff,
                &layer.attn_conv.base,
                ConvSide::Pre,
                DType::F16,
            )?;
            let qkv = tc_linear(&layer.qkv, &x_pre, None, DType::F32)?;
            let (q, k, v) = kernels::qkv_norm_rope_split(
                &qkv,
                &layer.q_norm,
                &layer.k_norm,
                args.pos_first,
                tp.q_heads,
                tp.kv_heads,
                args.eps,
            )?;
            let ring_k = ring.k.reshape((RING_ROWS, tp.kv_heads, HEAD_DIM))?;
            let ring_v = ring.v.reshape((RING_ROWS, tp.kv_heads, HEAD_DIM))?;
            let attn_o = kernels::block_attention(&BlockAttnInputs {
                q: &q,
                k_blk: &k,
                v_blk: &v,
                ring_k: &ring_k,
                ring_v: &ring_v,
                ctx_len: args.ctx_len,
                block_pos: args.pos_first,
            })?
            .reshape((rows, tp.q_width))?;
            let o_local = tc_linear(&layer.o, &attn_o, None, DType::F32)?;
            let o = push_reduce_hidden(args.w, &o_local)?.contiguous()?;
            let x_norm2 = kernels::dyn_conv_add_rms_norm(&ConvAddNormInputs {
                x: &o,
                coeff: &coeff,
                base: &layer.attn_conv.base,
                residual: &r,
                norm_w: &layer.post_norm,
                scale: 1.0,
                eps: args.eps,
            })?;

            let coeff2 = tc_linear(&layer.mlp_conv.proj, &x_norm2, None, DType::F32)?;
            let x_pre2 = kernels::dyn_conv(
                &x_norm2,
                &coeff2,
                &layer.mlp_conv.base,
                ConvSide::Pre,
                DType::F16,
            )?;
            let gu = tc_linear(&layer.gate_up, &x_pre2, None, DType::F32)?;
            let (act, row_scale) = kernels::swiglu_scaled(&gu)?;
            let y_local = tc_linear(&layer.down, &act, Some(&row_scale), DType::F32)?;
            let y = push_reduce_hidden(args.w, &y_local)?.contiguous()?;
            let next_norm = if l + 1 < num_layers {
                &args.w.layers[l + 1].input_norm
            } else {
                &args.w.norm
            };
            x_norm = kernels::dyn_conv_add_rms_norm(&ConvAddNormInputs {
                x: &y,
                coeff: &coeff2,
                base: &layer.mlp_conv.base,
                residual: &r,
                norm_w: next_norm,
                scale: 1.0,
                eps: args.eps,
            })?;
        }
        Ok(Some(x_norm))
    }
}

#[cfg(feature = "v100")]
pub(super) use v100_exec::{
    block_rows_v100, context_rows_v100, tc_linear, FastBlockArgs, FastContextArgs,
};

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Barrier, Mutex,
    };

    use candle_core::{DType, Device, Result, Tensor};

    use super::{
        super::{
            config::{CONV_TAPS, HEAD_DIM, INTERMEDIATE, LAYERS, SELECTOR_RANK},
            weights::{
                DrafterLayer, DrafterLinear, DrafterTp, DrafterWeights, DynConv, TestReduce,
                CONV_COEFFS, KV_WIDTH, Q_WIDTH,
            },
            HIDDEN, TAP_WIDTH,
        },
        push_reduce_hidden, push_reduce_hidden_to, uses_v100_push, PUSH_AR_MAX_ROWS,
    };

    const TEST_VOCAB: usize = 64;
    const STEP_REDUCTIONS: usize = 1 + 2 * LAYERS;

    fn tiny_weights(dev: &Device) -> Result<DrafterWeights> {
        let z_lin = |out: usize, inp: usize| {
            DrafterLinear::dense_only(Tensor::zeros((out, inp), DType::F32, dev)?)
        };
        let layer = || -> Result<DrafterLayer> {
            Ok(DrafterLayer {
                input_norm: Tensor::ones(HIDDEN, DType::F32, dev)?,
                post_norm: Tensor::ones(HIDDEN, DType::F32, dev)?,
                qkv: z_lin(Q_WIDTH + 2 * KV_WIDTH, HIDDEN)?,
                kv: z_lin(2 * KV_WIDTH, HIDDEN)?,
                o: z_lin(HIDDEN, Q_WIDTH)?,
                q_norm: Tensor::ones(HEAD_DIM, DType::F32, dev)?,
                k_norm: Tensor::ones(HEAD_DIM, DType::F32, dev)?,
                attn_conv: DynConv {
                    base: Tensor::zeros((2, CONV_TAPS, HIDDEN), DType::F32, dev)?,
                    proj: z_lin(CONV_COEFFS, HIDDEN)?,
                },
                mlp_conv: DynConv {
                    base: Tensor::zeros((2, CONV_TAPS, HIDDEN), DType::F32, dev)?,
                    proj: z_lin(CONV_COEFFS, HIDDEN)?,
                },
                gate_up: z_lin(2 * INTERMEDIATE, HIDDEN)?,
                down: z_lin(HIDDEN, INTERMEDIATE)?,
            })
        };
        Ok(DrafterWeights {
            tp: DrafterTp::replicated(),
            all_reduce: None,
            test_reduce: None,
            w8: false,
            fc: z_lin(HIDDEN, TAP_WIDTH)?,
            hidden_norm: Tensor::ones(HIDDEN, DType::F32, dev)?,
            norm: Tensor::ones(HIDDEN, DType::F32, dev)?,
            layers: vec![layer()?],
            hidden_projection: z_lin(SELECTOR_RANK, HIDDEN)?,
            pred_codebook: Tensor::zeros((TEST_VOCAB, SELECTOR_RANK), DType::F32, dev)?,
            succ_codebook: Tensor::zeros((TEST_VOCAB, SELECTOR_RANK), DType::F32, dev)?,
        })
    }

    fn counting_sum_reducer(world: usize, calls: Arc<AtomicUsize>) -> TestReduce {
        let barrier = Barrier::new(world);
        let parts: Mutex<Vec<Option<Tensor>>> = Mutex::new(vec![None; world]);
        let summed: Mutex<Option<Tensor>> = Mutex::new(None);
        Arc::new(move |rank: usize, xs: &Tensor| -> Result<Tensor> {
            assert!(
                xs.is_contiguous(),
                "push_allreduce input must be contiguous"
            );
            parts.lock().unwrap()[rank] = Some(xs.clone());
            barrier.wait();
            if rank == 0 {
                calls.fetch_add(1, Ordering::Relaxed);
                let mut guard = parts.lock().unwrap();
                let mut acc = guard[0].take().unwrap();
                for item in guard.iter_mut().skip(1) {
                    acc = (&acc + item.take().unwrap())?;
                }
                *summed.lock().unwrap() = Some(acc);
            }
            barrier.wait();
            let out = summed.lock().unwrap().as_ref().unwrap().clone();
            barrier.wait();
            Ok(out)
        })
    }

    #[test]
    fn push_reduce_hidden_handles_all_dflash2_step_shapes() -> Result<()> {
        let dev = Device::Cpu;
        let base = tiny_weights(&dev)?;
        assert!(!uses_v100_push(&base, 8));

        for world in [4usize, 8] {
            let calls = Arc::new(AtomicUsize::new(0));
            let reducer = counting_sum_reducer(world, Arc::clone(&calls));
            let shards: Vec<DrafterWeights> = (0..world)
                .map(|r| base.slice_for_tp_test(r, world, Some(Arc::clone(&reducer))))
                .collect::<Result<Vec<_>>>()?;

            for rows in [1usize, 8, 12, 16, PUSH_AR_MAX_ROWS] {
                calls.store(0, Ordering::Relaxed);
                std::thread::scope(|s| -> Result<()> {
                    let handles: Vec<_> = shards
                        .iter()
                        .enumerate()
                        .map(|(rank, ws)| {
                            s.spawn(move || -> Result<()> {
                                let dev = Device::Cpu;
                                // Transpose+narrow produces a non-contiguous view to verify contiguity normalization.
                                let full = Tensor::full(
                                    (rank + 1) as f32 * 0.25,
                                    (HIDDEN, rows + 2),
                                    &dev,
                                )?;
                                let non_contig = full.t()?.narrow(0, 1, rows)?;
                                assert!(!non_contig.is_contiguous());

                                for step_op in 0..STEP_REDUCTIONS {
                                    let out_f32 = push_reduce_hidden(ws, &non_contig)?;
                                    assert_eq!(out_f32.dims(), [rows, HIDDEN]);
                                    assert_eq!(out_f32.dtype(), DType::F32);
                                    let want = (1..=world).sum::<usize>() as f32 * 0.25;
                                    let vals = out_f32.flatten_all()?.to_vec1::<f32>()?;
                                    assert!(
                                        vals.iter().all(|&v| (v - want).abs() <= 1e-6),
                                        "world={world} rows={rows} op={step_op} mismatch"
                                    );
                                }
                                let out_f16 = push_reduce_hidden_to(ws, &non_contig, DType::F16)?;
                                assert_eq!(out_f16.dims(), [rows, HIDDEN]);
                                assert_eq!(out_f16.dtype(), DType::F16);
                                Ok(())
                            })
                        })
                        .collect();
                    for h in handles {
                        h.join().unwrap()?;
                    }
                    Ok(())
                })?;
                assert_eq!(calls.load(Ordering::Relaxed), STEP_REDUCTIONS + 1);
            }
        }

        let bad = Tensor::zeros((8, HIDDEN / 2), DType::F32, &dev)?;
        assert!(push_reduce_hidden(&base, &bad).is_err());
        Ok(())
    }

    #[test]
    fn mirrored_island_tp4_dflash2_agrees_with_zero_cross_island_collectives() -> Result<()> {
        const ISLAND_WORLD: usize = 4;
        const ROWS: usize = 8;
        let dev = Device::Cpu;
        let base = tiny_weights(&dev)?;

        let run_island = |island_id: usize| -> Result<(Vec<u32>, usize)> {
            let calls = Arc::new(AtomicUsize::new(0));
            let reducer = counting_sum_reducer(ISLAND_WORLD, Arc::clone(&calls));
            let shards: Vec<DrafterWeights> = (0..ISLAND_WORLD)
                .map(|r| base.slice_for_tp_test(r, ISLAND_WORLD, Some(Arc::clone(&reducer))))
                .collect::<Result<Vec<_>>>()?;

            let mut rank_bits: Vec<Vec<u32>> = vec![Vec::new(); ISLAND_WORLD];
            std::thread::scope(|s| -> Result<()> {
                let handles: Vec<_> = shards
                    .iter()
                    .enumerate()
                    .map(|(local_rank, ws)| {
                        s.spawn(move || -> Result<Vec<u32>> {
                            let dev = Device::Cpu;
                            // Identical per-local-rank partials on Island 0 (ranks 0..3) and Island 1 (ranks 4..7).
                            let seed_val = (local_rank + 1) as f32 * 0.125;
                            let mut h = Tensor::full(seed_val, (ROWS, HIDDEN), &dev)?;
                            for _ in 0..STEP_REDUCTIONS {
                                h = push_reduce_hidden(ws, &h)?;
                            }
                            let h_f16 = push_reduce_hidden_to(ws, &h, DType::F16)?;
                            let vals = h_f16
                                .to_dtype(DType::F32)?
                                .flatten_all()?
                                .to_vec1::<f32>()?;
                            Ok(vals.into_iter().map(f32::to_bits).collect())
                        })
                    })
                    .collect();
                for (r, h) in handles.into_iter().enumerate() {
                    rank_bits[r] = h.join().unwrap()?;
                }
                Ok(())
            })?;
            for r in 1..ISLAND_WORLD {
                assert_eq!(
                    rank_bits[0], rank_bits[r],
                    "island {island_id} rank {r} diverged from local rank 0"
                );
            }
            Ok((rank_bits.swap_remove(0), calls.load(Ordering::Relaxed)))
        };

        let (island0_bits, island0_calls) = run_island(0)?;
        let (island1_bits, island1_calls) = run_island(1)?;
        assert_eq!(island0_calls, STEP_REDUCTIONS + 1);
        assert_eq!(island1_calls, STEP_REDUCTIONS + 1);
        assert_eq!(
            island0_bits, island1_bits,
            "mirrored Island 0 and Island 1 DFlash2 outputs must be bit-identical"
        );
        Ok(())
    }
}
