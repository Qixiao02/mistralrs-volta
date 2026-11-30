use candle_core::{CudaStorage, DType, Error, Result, Shape, Storage, Tensor};
use mistralrs_quant::Comm;

use super::sequence_parallel::RowPlan;

const DUAL_ISLAND_WORLD: usize = 8;
const ISLAND_RANKS: usize = 4;

fn slice_ptr<T: candle_core::cuda_backend::CudaDType>(
    slice: &candle_core::cuda::cudarc::driver::CudaSlice<T>,
) -> u64 {
    use candle_core::cuda::cudarc::driver::DevicePtr;
    let (ptr, _guard) = slice.device_ptr(slice.stream());
    ptr
}

fn scatter_dual_island_tp8(
    comm: &candle_core::cuda::cudarc::nccl::safe::Comm,
    full: &Tensor,
    packet: &Tensor,
    plan: &RowPlan,
    width: usize,
) -> Result<Option<Tensor>> {
    if plan.world != DUAL_ISLAND_WORLD
        || plan.packet_rows == 0
        || width == 0
        || width % 4 != 0
        || !mistralrs_quant::v100_enabled()
    {
        return Ok(None);
    }
    let device = full.device().as_cuda_device()?;
    let count = plan.packet_rows * width;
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
    let mut part_pack = unsafe { device.alloc::<f32>(ISLAND_RANKS * count)? };
    {
        let (storage, layout) = packet.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else {
            unreachable!();
        };
        let (offset, _) = layout.contiguous_offsets().unwrap();
        let storage = storage.as_cuda_slice::<f32>()?;
        if rank >= ISLAND_RANKS {
            let begin_own_part = offset + partner * count;
            device
                .memcpy_dtod(
                    &storage.slice(begin_own_part..begin_own_part + count),
                    &mut part_pack.slice_mut(island_idx * count..(island_idx + 1) * count),
                )
                .map_err(Error::debug)?;
        }
        let (p0, mut rest) = part_pack.split_at_mut(count);
        let (p1, mut rest) = rest.split_at_mut(count);
        let (p2, p3) = rest.split_at_mut(count);
        let mut part_views = [p0, p1, p2, p3];
        let mut group = comm.group();
        for (i, (r_self, r_part)) in recv_self.iter_mut().zip(part_views.iter_mut()).enumerate() {
            if let Some(r_self) = r_self {
                let peer = island_base + i;
                let peer_partner = peer ^ 4;
                let begin_self = offset + peer * count;
                let begin_part = offset + peer_partner * count;
                group
                    .send(storage.slice(begin_self..begin_self + count), peer as i32)
                    .map_err(Error::debug)?;
                group
                    .recv(r_self.slice_mut(..), peer as i32)
                    .map_err(Error::debug)?;
                group
                    .send(storage.slice(begin_part..begin_part + count), peer as i32)
                    .map_err(Error::debug)?;
                group
                    .recv(r_part.slice_mut(..), peer as i32)
                    .map_err(Error::debug)?;
            }
        }
    }
    let part_pack_ptr = slice_ptr(&part_pack);
    if rank < ISLAND_RANKS {
        let mut part_ptrs = [0u64; ISLAND_RANKS];
        for i in 0..ISLAND_RANKS {
            part_ptrs[i] = if i == island_idx {
                packet_base_ptr + (partner as u64) * count_bytes
            } else {
                part_pack_ptr + (i as u64) * count_bytes
            };
        }
        let mut a_partner = unsafe { device.alloc::<f32>(count)? };
        if !mistralrs_quant::v100_ordered_sum_f32_into(
            packet,
            &part_ptrs,
            &mut a_partner,
            plan.packet_rows,
            0,
            width,
        )? {
            candle_core::bail!("v100_ordered_sum_f32_into failed on dual-island prefix sum");
        }
        {
            let mut group = comm.group();
            group
                .send(a_partner.slice(..), partner as i32)
                .map_err(Error::debug)?;
            group
                .recv(part_pack.slice_mut(..), partner as i32)
                .map_err(Error::debug)?;
        }
        if plan.local_rows == 0 {
            return plan.local(full).map(Some);
        }
        let mut ptrs = [0u64; DUAL_ISLAND_WORLD];
        for i in 0..ISLAND_RANKS {
            ptrs[i] = match &recv_self[i] {
                Some(s) => slice_ptr(s),
                None => packet_base_ptr + (rank as u64) * count_bytes,
            };
            ptrs[ISLAND_RANKS + i] = part_pack_ptr + (i as u64) * count_bytes;
        }
        mistralrs_quant::v100_ordered_sum_f32_ptrs(
            packet,
            &ptrs,
            plan.local_rows,
            plan.packet_offset,
            width,
        )
    } else {
        let mut a_self = unsafe { device.alloc::<f32>(count)? };
        {
            let mut group = comm.group();
            group
                .recv(a_self.slice_mut(..), partner as i32)
                .map_err(Error::debug)?;
            group
                .send(part_pack.slice(..), partner as i32)
                .map_err(Error::debug)?;
        }
        drop(part_pack);
        if plan.local_rows == 0 {
            return plan.local(full).map(Some);
        }
        let mut ptrs = [0u64; ISLAND_RANKS + 1];
        ptrs[0] = slice_ptr(&a_self);
        for i in 0..ISLAND_RANKS {
            ptrs[1 + i] = match &recv_self[i] {
                Some(s) => slice_ptr(s),
                None => packet_base_ptr + (rank as u64) * count_bytes,
            };
        }
        mistralrs_quant::v100_ordered_sum_f32_ptrs(
            packet,
            &ptrs,
            plan.local_rows,
            plan.packet_offset,
            width,
        )
    }
}

pub(super) fn scatter(comm: &Comm, full: &Tensor, plan: &RowPlan) -> Result<Tensor> {
    let Comm::Nccl(comm) = comm else {
        candle_core::bail!("ordered sequence-parallel attention requires NCCL");
    };
    let (rows, width) = full.dims2()?;
    if rows != plan.rows || full.dtype() != DType::F32 {
        candle_core::bail!("ordered attention expects the row plan's full f32 partial");
    }
    let packet = if plan.transport_rows == plan.rows && plan.start == plan.origin {
        full.contiguous()?
    } else {
        plan.pad_global(full)?
    };
    let device = full.device().as_cuda_device()?;
    if let Some(summed) = scatter_dual_island_tp8(comm.inner(), full, &packet, plan, width)? {
        return Ok(summed);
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
        let Storage::Cuda(storage) = &*storage else {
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
                    .map_err(Error::debug)?;
                group
                    .recv(recv.slice_mut(..), peer as i32)
                    .map_err(Error::debug)?;
            }
        }
    }
    if plan.local_rows == 0 {
        return plan.local(full);
    }
    let local = packet.narrow(0, rank * plan.packet_rows, plan.packet_rows)?;
    if let Some(summed) = mistralrs_quant::v100_ordered_sum_f32(
        &local,
        &received,
        plan.world,
        plan.local_rows,
        plan.packet_offset,
        width,
    )? {
        return Ok(summed);
    }
    let rows = received.into_iter().map(|source| {
        let contribution = match source {
            Some(data) => Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(data, device.clone())),
                Shape::from((plan.packet_rows, width)),
            )),
            None => local.clone(),
        };
        plan.trim_packet(&contribution)
    });
    sum_by_rank(rows)
}

fn sum_by_rank(mut rows: impl Iterator<Item = Result<Tensor>>) -> Result<Tensor> {
    let first = rows.next().unwrap()?;
    rows.try_fold(first, |total, next| &total + &next?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn ordered_attention_sums_in_source_rank_order() -> Result<()> {
        let partials = [1e20f32, 1.0, -1e20, 1.0];
        let rows = partials
            .into_iter()
            .map(|value| Tensor::from_slice(&[value], (1, 1), &Device::Cpu));
        let total = sum_by_rank(rows)?;
        assert_eq!(total.flatten_all()?.to_vec1::<f32>()?, [1.0]);
        Ok(())
    }
}
