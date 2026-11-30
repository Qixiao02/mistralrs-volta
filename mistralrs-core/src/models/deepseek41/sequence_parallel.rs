use candle_core::{Result, Tensor};

const ROW_ALIGNMENT: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowPlan {
    pub start: usize,
    pub rows: usize,
    pub rank: usize,
    pub world: usize,
    pub origin: usize,
    pub packet_rows: usize,
    pub transport_rows: usize,
    pub local_start: usize,
    pub local_offset: usize,
    pub local_rows: usize,
    pub packet_offset: usize,
}

impl RowPlan {
    pub fn new(start: usize, rows: usize, rank: usize, world: usize) -> Result<Self> {
        if rows == 0 || world == 0 || rank >= world {
            candle_core::bail!("invalid sequence-parallel row ownership");
        }
        let origin = start / ROW_ALIGNMENT * ROW_ALIGNMENT;
        let lead = start - origin;
        let packet_rows = (lead + rows)
            .div_ceil(world)
            .next_multiple_of(ROW_ALIGNMENT);
        let packet_start = origin + rank * packet_rows;
        let local_start = packet_start.max(start).min(start + rows);
        let local_end = (packet_start + packet_rows)
            .min(start + rows)
            .max(local_start);
        Ok(Self {
            start,
            rows,
            rank,
            world,
            origin,
            packet_rows,
            transport_rows: packet_rows * world,
            local_start,
            local_offset: local_start - start,
            local_rows: local_end - local_start,
            packet_offset: (start.saturating_sub(packet_start)).min(packet_rows),
        })
    }

    pub fn local(&self, full: &Tensor) -> Result<Tensor> {
        if full.dim(0)? != self.rows {
            candle_core::bail!("replicated rows differ from the sequence-parallel plan");
        }
        full.narrow(0, self.local_offset, self.local_rows)
    }

    pub fn pad_local(&self, local: &Tensor) -> Result<Tensor> {
        if local.dim(0)? != self.local_rows {
            candle_core::bail!("local rows differ from the sequence-parallel plan");
        }
        pad(local, self.packet_offset, self.packet_rows)
    }

    pub fn trim_gathered(&self, all: &Tensor) -> Result<Tensor> {
        if all.dim(0)? != self.transport_rows {
            candle_core::bail!("gathered rows differ from the sequence-parallel plan");
        }
        all.narrow(0, self.start - self.origin, self.rows)
    }

    pub fn pad_global(&self, full: &Tensor) -> Result<Tensor> {
        if full.dim(0)? != self.rows {
            candle_core::bail!("partial rows differ from the sequence-parallel plan");
        }
        pad(full, self.start - self.origin, self.transport_rows)
    }

    pub fn trim_packet(&self, packet: &Tensor) -> Result<Tensor> {
        if packet.dim(0)? != self.packet_rows {
            candle_core::bail!("scattered rows differ from the sequence-parallel plan");
        }
        packet.narrow(0, self.packet_offset, self.local_rows)
    }

    pub fn tail_rank(&self) -> usize {
        (self.start - self.origin + self.rows - 1) / self.packet_rows
    }
}

fn pad(rows: &Tensor, leading: usize, total: usize) -> Result<Tensor> {
    let mut shape = rows.dims().to_vec();
    let after = total - leading - shape[0];
    if leading == 0 && after == 0 {
        return rows.contiguous();
    }
    #[cfg(feature = "v100")]
    if rows.dtype() == candle_core::DType::I32 && rows.device().is_cuda() {
        let count = shape[0];
        shape[0] = total;
        let packet = Tensor::zeros(shape, rows.dtype(), rows.device())?;
        if count > 0 {
            super::attn_fast::copy_rows_i32(rows, 0, &packet, leading, count)?;
        }
        return Ok(packet);
    }
    let mut parts = Vec::with_capacity(3);
    if leading > 0 {
        shape[0] = leading;
        parts.push(Tensor::zeros(shape.clone(), rows.dtype(), rows.device())?);
    }
    if rows.dim(0)? > 0 {
        parts.push(rows.clone());
    }
    if after > 0 {
        shape[0] = after;
        parts.push(Tensor::zeros(shape, rows.dtype(), rows.device())?);
    }
    Tensor::cat(&parts, 0)?.contiguous()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn packet_transport_preserves_real_rows_at_odd_and_ragged_boundaries() -> Result<()> {
        for start in [0, 1, 17, 128] {
            for rows in [1, 255, 256, 257, 8570, 8571, 8576] {
                let full =
                    Tensor::arange(0u32, (rows * 2) as u32, &Device::Cpu)?.reshape((rows, 2))?;
                let plans = (0..4)
                    .map(|rank| RowPlan::new(start, rows, rank, 4))
                    .collect::<Result<Vec<_>>>()?;
                let packets = plans
                    .iter()
                    .map(|p| p.pad_local(&p.local(&full)?))
                    .collect::<Result<Vec<_>>>()?;
                let all = Tensor::cat(&packets, 0)?;
                assert_eq!(
                    plans[0].trim_gathered(&all)?.to_vec2::<u32>()?,
                    full.to_vec2::<u32>()?
                );
                assert_eq!(plans.iter().map(|p| p.local_rows).sum::<usize>(), rows);
                for p in plans {
                    assert_eq!((p.origin + p.rank * p.packet_rows) % ROW_ALIGNMENT, 0);
                    let packet =
                        p.pad_global(&full)?
                            .narrow(0, p.rank * p.packet_rows, p.packet_rows)?;
                    assert_eq!(
                        p.trim_packet(&packet)?.to_vec2::<u32>()?,
                        p.local(&full)?.to_vec2::<u32>()?
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mixed_prompt_has_one_short_real_tail_and_transport_only_padding() -> Result<()> {
        let plans = (0..4)
            .map(|rank| RowPlan::new(0, 8570, rank, 4))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(
            plans.iter().map(|p| p.local_rows).collect::<Vec<_>>(),
            [2144, 2144, 2144, 2138]
        );
        assert!(plans
            .iter()
            .all(|p| p.transport_rows == 8576 && p.tail_rank() == 3));
        let p = RowPlan::new(1, 256, 0, 4)?;
        assert_eq!(p.packet_offset, 1);
        let x = Tensor::ones((p.local_rows, 3), DType::F32, &Device::Cpu)?;
        assert_eq!(p.pad_local(&x)?.to_vec2::<f32>()?[0], [0.; 3]);
        assert!(RowPlan::new(0, 0, 0, 4).is_err());
        assert!(RowPlan::new(0, 256, 4, 4).is_err());
        Ok(())
    }
}
