//! Routed experts plus the shared expert. Routing weights are folded into the activation before the
//! down projection, the clamps follow training, and the routed rows are summed in f32.

use std::{ops::Range, sync::Arc};

use candle_core::{DType, Result, Tensor, D};
use mistralrs_quant::{distributed::AllGather, Comm, QuantMethod};

use super::{
    layer::Probe,
    moe_fast::MoeFast,
    ops::{clamped_swiglu, linear_f32, quant_forward},
    route::{route_tensor, RouteReplay, RouteSettings},
};

#[cfg(any(feature = "v100", test))]
pub(super) mod cache_policy;

pub struct Expert {
    pub gate: Arc<dyn QuantMethod>,
    pub up: Arc<dyn QuantMethod>,
    pub down: Arc<dyn QuantMethod>,
}

pub struct BalancedMoeTp {
    comm: Arc<Comm>,
    gather: AllGather,
    pub output: Range<usize>,
    hidden: usize,
}

impl BalancedMoeTp {
    pub(super) fn new(comm: &Arc<Comm>, output: Range<usize>, hidden: usize) -> Self {
        Self {
            comm: comm.clone(),
            gather: AllGather::new(comm, 1),
            output,
            hidden,
        }
    }

    pub(super) fn gather_activation(&self, act: &Tensor) -> Result<Tensor> {
        let mut shape = act.dims().to_vec();
        let width = *shape.last().unwrap();
        let rows = act.elem_count() / width;
        let local = act.reshape((rows, width))?.contiguous()?;
        let full = self.gather.all_gather(&local)?;
        *shape.last_mut().unwrap() = full.dim(1)?;
        full.reshape(shape)
    }

    pub(super) fn gather_activation_pair(
        &self,
        routed: &Tensor,
        shared: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let &[tokens, topk, width] = routed.dims() else {
            candle_core::bail!("unexpected routed activation shape {:?}", routed.dims());
        };
        let routed_rows = tokens * topk;
        let shared_rows = shared.dim(0)?;
        let (routed_full_2d, shared_full) = self.gather.all_gather_dim1_pair(
            &routed.reshape((routed_rows, width))?,
            &shared.reshape((shared_rows, width))?,
        )?;
        let full_width = routed_full_2d.dim(1)?;
        let routed_full = routed_full_2d.reshape((tokens, topk, full_width))?;
        Ok((routed_full, shared_full))
    }

    pub(super) fn gather_output(&self, local: &Tensor) -> Result<Tensor> {
        if self.comm.world_size() == 1 {
            return self.pad_output(local);
        }
        self.gather.all_gather(&local.contiguous()?)
    }

    #[cfg(feature = "v100")]
    pub(super) fn scatter_rows(
        &self,
        local: &Tensor,
        plan: &super::sequence_parallel::RowPlan,
        reduce: &super::layer::Reducer,
    ) -> Result<Tensor> {
        #[cfg(feature = "nccl")]
        if let Comm::Nccl(comm) = self.comm.as_ref() {
            let (rows, width) = local.dims2()?;
            if rows != plan.rows || local.dtype() != DType::F32 {
                candle_core::bail!("balanced MoE scatter expects the row plan's f32 local output");
            }
            let packet = if plan.transport_rows == plan.rows && plan.start == plan.origin {
                local.contiguous()?
            } else {
                plan.pad_global(local)?
            };
            let device = local.device().as_cuda_device()?;
            if let Some(gathered) =
                self.scatter_rows_tp8(comm.inner(), local, &packet, plan, width)?
            {
                return Ok(gathered);
            }
            let count = plan.packet_rows * width;
            let rank = plan.rank;
            let mut received = (0..plan.world)
                .map(|peer| {
                    (peer != rank)
                        .then(|| unsafe { device.alloc::<f32>(count) })
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()?;
            {
                let (storage, layout) = packet.storage_and_layout();
                let candle_core::Storage::Cuda(storage) = &*storage else {
                    unreachable!();
                };
                let (offset, _) = layout.contiguous_offsets().unwrap();
                let storage = storage.as_cuda_slice::<f32>()?;
                let mut group = comm.inner().group();
                for (peer, recv) in received.iter_mut().enumerate() {
                    if let Some(recv) = recv {
                        let begin = offset + peer * count;
                        group
                            .send(storage.slice(begin..begin + count), peer as i32)
                            .map_err(candle_core::Error::debug)?;
                        group
                            .recv(recv.slice_mut(..), peer as i32)
                            .map_err(candle_core::Error::debug)?;
                    }
                }
            }
            if plan.local_rows == 0 {
                return Tensor::zeros((0, self.hidden), DType::F32, local.device());
            }
            let own = packet.narrow(0, rank * plan.packet_rows, plan.packet_rows)?;
            if width * plan.world == self.hidden {
                if let Some(gathered) = mistralrs_quant::v100_gather_peers_wrc_16b(
                    &own,
                    &received,
                    plan.world,
                    plan.local_rows,
                    plan.packet_offset,
                    width,
                )? {
                    return Ok(gathered);
                }
            }
            let parts = received
                .into_iter()
                .map(|source| {
                    let contribution = match source {
                        Some(data) => Tensor::from((
                            candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
                                data,
                                device.clone(),
                            )),
                            candle_core::Shape::from((plan.packet_rows, width)),
                        )),
                        None => own.clone(),
                    };
                    plan.trim_packet(&contribution)
                })
                .collect::<Result<Vec<_>>>()?;
            return Tensor::cat(&parts, 1);
        }
        reduce.scatter_rows(&self.pad_output(local)?, plan)
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    fn scatter_rows_tp8(
        &self,
        comm: &candle_core::cuda::cudarc::nccl::safe::Comm,
        local: &Tensor,
        packet: &Tensor,
        plan: &super::sequence_parallel::RowPlan,
        width: usize,
    ) -> Result<Option<Tensor>> {
        use candle_core::cuda::cudarc::driver::DevicePtr;

        const DUAL_ISLAND_WORLD: usize = 8;
        const ISLAND_RANKS: usize = 4;

        let count = plan.packet_rows * width;
        if plan.world != DUAL_ISLAND_WORLD
            || count == 0
            || width * plan.world != self.hidden
            || (width * std::mem::size_of::<f32>()) % 16 != 0
            || !mistralrs_quant::v100_enabled()
        {
            return Ok(None);
        }
        let device = local.device().as_cuda_device()?;
        let rank = plan.rank;
        let island_base = rank & !3;
        let island_idx = rank & 3;
        let partner = rank ^ 4;
        let packet_base_ptr = mistralrs_quant::v100_device_ptr::<f32>(packet)?;
        let count_bytes = (count * std::mem::size_of::<f32>()) as u64;
        let mut recv_self = (0..ISLAND_RANKS)
            .map(|i| {
                (i != island_idx)
                    .then(|| unsafe { device.alloc::<f32>(count) })
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut send_remote_pack = unsafe { device.alloc::<f32>(ISLAND_RANKS * count)? };
        let mut recv_remote_pack = unsafe { device.alloc::<f32>(ISLAND_RANKS * count)? };
        {
            let (storage, layout) = packet.storage_and_layout();
            let candle_core::Storage::Cuda(storage) = &*storage else {
                unreachable!();
            };
            let (offset, _) = layout.contiguous_offsets().unwrap();
            let storage = storage.as_cuda_slice::<f32>()?;
            let begin_own_part = offset + partner * count;
            device
                .memcpy_dtod(
                    &storage.slice(begin_own_part..begin_own_part + count),
                    &mut send_remote_pack.slice_mut(island_idx * count..(island_idx + 1) * count),
                )
                .map_err(candle_core::Error::debug)?;
            {
                let (p0, mut rest) = send_remote_pack.split_at_mut(count);
                let (p1, mut rest) = rest.split_at_mut(count);
                let (p2, p3) = rest.split_at_mut(count);
                let mut part_views = [p0, p1, p2, p3];
                let mut group = comm.group();
                for (i, (r_self, r_part)) in
                    recv_self.iter_mut().zip(part_views.iter_mut()).enumerate()
                {
                    if let Some(r_self) = r_self {
                        let peer = island_base + i;
                        let peer_partner = peer ^ 4;
                        let begin_self = offset + peer * count;
                        let begin_part = offset + peer_partner * count;
                        group
                            .send(storage.slice(begin_self..begin_self + count), peer as i32)
                            .map_err(candle_core::Error::debug)?;
                        group
                            .recv(r_self.slice_mut(..), peer as i32)
                            .map_err(candle_core::Error::debug)?;
                        group
                            .send(storage.slice(begin_part..begin_part + count), peer as i32)
                            .map_err(candle_core::Error::debug)?;
                        group
                            .recv(r_part.slice_mut(..), peer as i32)
                            .map_err(candle_core::Error::debug)?;
                    }
                }
            }
            {
                let mut group = comm.group();
                group
                    .send(send_remote_pack.slice(..), partner as i32)
                    .map_err(candle_core::Error::debug)?;
                group
                    .recv(recv_remote_pack.slice_mut(..), partner as i32)
                    .map_err(candle_core::Error::debug)?;
            }
        }
        drop(send_remote_pack);
        if plan.local_rows == 0 {
            return Tensor::zeros((0, self.hidden), DType::F32, local.device()).map(Some);
        }
        let remote_base_ptr = {
            let (ptr, _guard) = recv_remote_pack.device_ptr(recv_remote_pack.stream());
            ptr
        };
        let mut ptrs = [0u64; DUAL_ISLAND_WORLD];
        for w in 0..DUAL_ISLAND_WORLD {
            let i = w & 3;
            ptrs[w] = if (w & !3) == island_base {
                match &recv_self[i] {
                    Some(s) => {
                        let (ptr, _guard) = s.device_ptr(s.stream());
                        ptr
                    }
                    None => packet_base_ptr + (rank as u64) * count_bytes,
                }
            } else {
                remote_base_ptr + (i as u64) * count_bytes
            };
        }
        mistralrs_quant::v100_gather_peers_wrc_16b_ptrs::<f32>(
            packet,
            &ptrs,
            plan.local_rows,
            plan.packet_offset,
            width,
        )
    }

    pub(super) fn pad_output(&self, local: &Tensor) -> Result<Tensor> {
        let rows = local.dim(0)?;
        let mut parts = Vec::with_capacity(3);
        if self.output.start > 0 {
            parts.push(Tensor::zeros(
                (rows, self.output.start),
                local.dtype(),
                local.device(),
            )?);
        }
        parts.push(local.clone());
        if self.output.end < self.hidden {
            parts.push(Tensor::zeros(
                (rows, self.hidden - self.output.end),
                local.dtype(),
                local.device(),
            )?);
        }
        Tensor::cat(&parts, 1)
    }
}

pub struct Moe {
    /// `[experts, hidden]` f32.
    pub router: Tensor,
    pub bias: Vec<f32>,
    pub route: RouteSettings,
    /// This rank's gate/up rows and its down rows or K slice, according to the TP policy.
    pub routed: Expert,
    pub shared: Expert,
    pub routed_limit: f32,
    pub shared_limit: f32,
    /// Set by `into_fast`, which also turns `router` into BF16; the reference path is then off.
    pub fast: Option<MoeFast>,
    pub route_replay: Option<RouteReplay>,
    pub host_cache_slots: Option<std::num::NonZeroUsize>,
    pub host_cache_backend: crate::models::deepseek41::fast::HostCacheBackend,
    pub balanced_tp: Option<BalancedMoeTp>,
    pub(crate) mxfp4_routed: Option<(
        Arc<super::direct_load::Mxfp4ExpertLinear>,
        Arc<super::direct_load::Mxfp4ExpertLinear>,
        Arc<super::direct_load::Mxfp4ExpertLinear>,
    )>,
}

impl Moe {
    #[cfg(test)]
    pub(super) fn selection_scores(&self, x: &Tensor) -> Result<Vec<f32>> {
        #[cfg(feature = "v100")]
        if self.fast.is_some() {
            return self.fast_selection_scores(x);
        }
        let logits = linear_f32(x, &self.router)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(super::route::selection_scores(
            &logits, &self.bias, self.route,
        ))
    }

    /// `x` is `[T, hidden]` f32 after the input norm; returns this rank's partial sum `[T, hidden]` f32.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_probed(x, &mut |_, _| Ok(()))
    }

    pub fn forward_probed(&self, x: &Tensor, probe: Probe) -> Result<Tensor> {
        self.forward_probed_at(x, 0, probe)
    }

    pub fn forward_probed_at(&self, x: &Tensor, start: usize, probe: Probe) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if self.fast.is_some() {
            return self.forward_fast_at(&x.to_dtype(DType::F16)?.contiguous()?, start, probe);
        }
        let (ids, weights) = match &self.route_replay {
            Some(replay) => replay.rows(start, x.dim(0)?)?,
            None => route_tensor(&linear_f32(x, &self.router)?, &self.bias, self.route)?,
        };
        probe("route_indices", &ids)?;
        probe("route_weights", &weights)?;
        let routed = self.routed_rows(x, &ids, &weights)?.sum(1)?;
        let shared = self.shared_rows(x)?;
        let output = (routed + shared)?;
        match &self.balanced_tp {
            Some(tp) => tp.pad_output(&output),
            None => Ok(output),
        }
    }

    /// `[T, topk, hidden]` f32: expert `e`'s `down(w * clamped_swiglu(gate(x), up(x)))` for every route.
    fn routed_rows(&self, x: &Tensor, ids: &Tensor, weights: &Tensor) -> Result<Tensor> {
        let input = x.unsqueeze(1)?;
        let gate = self.routed.gate.gather_forward(&input, ids)?;
        let up = self.routed.up.gather_forward(&input, ids)?;
        let act = clamped_swiglu(&gate, &up, self.routed_limit)?
            .broadcast_mul(&weights.unsqueeze(D::Minus1)?)?
            .to_dtype(gate.dtype())?;
        let act = match &self.balanced_tp {
            Some(tp) => tp.gather_activation(&act)?,
            None => act,
        };
        self.routed
            .down
            .gather_forward(&act, ids)?
            .to_dtype(DType::F32)
    }

    fn shared_rows(&self, x: &Tensor) -> Result<Tensor> {
        let gate = quant_forward(&self.shared.gate, x)?;
        let up = quant_forward(&self.shared.up, x)?;
        let act = clamped_swiglu(&gate, &up, self.shared_limit)?;
        let act = match &self.balanced_tp {
            Some(tp) => tp.gather_activation(&act)?,
            None => act,
        };
        quant_forward(&self.shared.down, &act)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;
    use candle_nn::Linear;
    use mistralrs_quant::{QuantMethodConfig, UnquantLinear};

    use super::*;
    use crate::models::deepseek41::config::ScoreFunc;

    const HIDDEN: usize = 6;
    const WIDTH: usize = 5;
    const EXPERTS: usize = 4;
    const TOPK: usize = 2;
    const LIMIT: f32 = 1.5;
    const REPLAY_TOLERANCE: f32 = 1e-4;

    #[test]
    fn balanced_activation_copy_and_output_padding_preserve_owned_rows() -> Result<()> {
        let comm = Arc::new(Comm::from_device(
            mistralrs_quant::Id::new(),
            &Device::Cpu,
            0,
            1,
        )?);
        let tp = BalancedMoeTp::new(&comm, 2..4, HIDDEN);
        let backing = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (3, 2), &Device::Cpu)?;
        let act = backing.narrow(0, 1, 1)?;
        assert_eq!(
            tp.gather_activation(&act)?.to_vec2::<f32>()?,
            vec![vec![3., 4.]]
        );
        assert_eq!(
            tp.pad_output(&act)?.to_vec2::<f32>()?,
            vec![vec![0., 0., 3., 4., 0., 0.]]
        );
        Ok(())
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn random(shape: &[usize], seed: &mut u64, scale: f32) -> Tensor {
        let count: usize = shape.iter().product();
        Tensor::from_vec(
            (0..count).map(|_| lcg(seed) * scale).collect::<Vec<_>>(),
            shape.to_vec(),
            &Device::Cpu,
        )
        .unwrap()
    }

    fn layer(weight: Tensor) -> Arc<dyn QuantMethod> {
        Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(weight, None))).unwrap(),
        )
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    fn silu(v: f64) -> f64 {
        v / (1.0 + (-v).exp())
    }

    fn mat_vec(w: &[f32], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c]).sum())
            .collect()
    }

    #[test]
    fn matches_a_scalar_moe_with_clamps_weights_in_the_activation_and_a_shared_expert() -> Result<()>
    {
        let mut seed = 77;
        let tokens = 3;
        let routed_w = [
            random(&[EXPERTS, WIDTH, HIDDEN], &mut seed, 1.5),
            random(&[EXPERTS, WIDTH, HIDDEN], &mut seed, 1.5),
            random(&[EXPERTS, HIDDEN, WIDTH], &mut seed, 1.0),
        ];
        let shared_w = [
            random(&[WIDTH, HIDDEN], &mut seed, 1.5),
            random(&[WIDTH, HIDDEN], &mut seed, 1.5),
            random(&[HIDDEN, WIDTH], &mut seed, 1.0),
        ];
        let router = random(&[EXPERTS, HIDDEN], &mut seed, 1.0);
        let bias = vec![0.0f32, 0.3, -0.2, 0.1];
        let settings = RouteSettings {
            experts: EXPERTS,
            topk: TOPK,
            score_func: ScoreFunc::SqrtSoftplus,
            norm_topk: true,
            scale: 1.5,
        };
        let mut moe = Moe {
            router: router.clone(),
            bias: bias.clone(),
            route: settings,
            routed: Expert {
                gate: layer(routed_w[0].clone()),
                up: layer(routed_w[1].clone()),
                down: layer(routed_w[2].clone()),
            },
            shared: Expert {
                gate: layer(shared_w[0].clone()),
                up: layer(shared_w[1].clone()),
                down: layer(shared_w[2].clone()),
            },
            routed_limit: LIMIT,
            shared_limit: LIMIT,
            fast: None,
            route_replay: None,
            host_cache_slots: None,
            host_cache_backend: Default::default(),
            balanced_tp: None,
            mxfp4_routed: None,
        };
        let x = random(&[tokens, HIDDEN], &mut seed, 2.0);
        let out = flat(&moe.forward(&x)?);

        let (xv, rv) = (flat(&x), flat(&router));
        let rw: Vec<Vec<f32>> = routed_w.iter().map(flat).collect();
        let sw: Vec<Vec<f32>> = shared_w.iter().map(flat).collect();
        let ffn = |w: [&[f32]; 3], x: &[f64], weight: f64| -> Vec<f64> {
            let gate = mat_vec(w[0], WIDTH, HIDDEN, x);
            let up = mat_vec(w[1], WIDTH, HIDDEN, x);
            let act: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| {
                    silu(g.min(LIMIT as f64)) * u.clamp(-(LIMIT as f64), LIMIT as f64) * weight
                })
                .collect();
            mat_vec(w[2], HIDDEN, WIDTH, &act)
        };
        for t in 0..tokens {
            let row: Vec<f64> = xv[t * HIDDEN..(t + 1) * HIDDEN]
                .iter()
                .map(|&v| v as f64)
                .collect();
            let logits: Vec<f32> = mat_vec(&rv, EXPERTS, HIDDEN, &row)
                .iter()
                .map(|&v| v as f32)
                .collect();
            let routing = crate::models::deepseek41::route::route(&logits, &bias, settings);
            let mut expected = ffn([&sw[0], &sw[1], &sw[2]], &row, 1.0);
            for k in 0..TOPK {
                let e = routing.ids[k] as usize;
                let slice = |m: usize, rows: usize, cols: usize| {
                    &rw[m][e * rows * cols..(e + 1) * rows * cols]
                };
                let part = ffn(
                    [
                        slice(0, WIDTH, HIDDEN),
                        slice(1, WIDTH, HIDDEN),
                        slice(2, HIDDEN, WIDTH),
                    ],
                    &row,
                    routing.weights[k] as f64,
                );
                for (a, b) in expected.iter_mut().zip(part) {
                    *a += b;
                }
            }
            for d in 0..HIDDEN {
                assert!(
                    (out[t * HIDDEN + d] as f64 - expected[d]).abs() < 1e-4,
                    "t {t} d {d}"
                );
            }
        }
        let (ids, weights) = route_tensor(&linear_f32(&x, &moe.router)?, &moe.bias, settings)?;
        moe.router = (&moe.router * -1.0)?;
        let changed = flat(&moe.forward(&x)?);
        assert!(changed
            .iter()
            .zip(&out)
            .any(|(a, b)| (a - b).abs() > REPLAY_TOLERANCE));
        moe.route_replay = Some(RouteReplay { ids, weights });
        for start in 0..tokens {
            let replayed =
                flat(&moe.forward_probed_at(&x.narrow(0, start, 1)?, start, &mut |_, _| Ok(()))?);
            assert!(replayed
                .iter()
                .zip(&out[start * HIDDEN..(start + 1) * HIDDEN])
                .all(|(a, b)| (a - b).abs() < REPLAY_TOLERANCE));
        }
        Ok(())
    }
}
