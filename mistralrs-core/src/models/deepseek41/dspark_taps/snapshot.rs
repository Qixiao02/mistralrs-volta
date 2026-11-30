use candle_core::{DType, Device, Error, Result};

use super::{DsparkTaps, TapRows, DRAFT_WINDOW, RETAIN_ROWS, TAP_LAYERS};
use crate::models::deepseek41::state::active_snapshot::{capture_f32_plane, restore_f32_plane};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Plane {
    start: usize,
    rows: usize,
    bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ActiveTapLayout {
    position: usize,
    width: usize,
    planes: [Plane; TAP_LAYERS.len()],
    pub(crate) serialized_bytes: usize,
    pub(crate) transfer_bytes: usize,
}

impl DsparkTaps {
    pub(crate) fn active_snapshot_layout(
        &self,
        position: usize,
        width: usize,
    ) -> Result<ActiveTapLayout> {
        if position == 0 || width == 0 {
            candle_core::bail!("active DSpark taps require a committed nonempty window");
        }
        let mut planes = [Plane::default(); TAP_LAYERS.len()];
        let mut serialized_bytes = 0usize;
        let mut transfer_bytes = 0;
        for (out, layer) in planes.iter_mut().zip(&self.layers) {
            let layer = layer
                .as_ref()
                .ok_or_else(|| Error::msg("active DSpark taps are incomplete"))?;
            let (rows, actual_width) = layer.values.dims2()?;
            if layer.start.checked_add(rows) != Some(position)
                || !(position.min(DRAFT_WINDOW)..=RETAIN_ROWS).contains(&rows)
                || actual_width != width
                || layer.values.dtype() != DType::F32
                || !layer.values.is_contiguous()
            {
                candle_core::bail!("invalid committed DSpark tap span");
            }
            let bytes = rows
                .checked_mul(width)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .ok_or_else(too_large)?;
            serialized_bytes = serialized_bytes.checked_add(bytes).ok_or_else(too_large)?;
            transfer_bytes = transfer_bytes.max(bytes);
            *out = Plane {
                start: layer.start,
                rows,
                bytes,
            };
        }
        Ok(ActiveTapLayout {
            position,
            width,
            planes,
            serialized_bytes,
            transfer_bytes,
        })
    }

    pub(crate) fn capture_active_snapshot(
        &self,
        layout: &ActiveTapLayout,
        output: &mut [u8],
    ) -> Result<()> {
        if output.len() != layout.serialized_bytes
            || &self.active_snapshot_layout(layout.position, layout.width)? != layout
        {
            candle_core::bail!("active DSpark tap capture layout changed");
        }
        let mut output = output;
        for (plane, layer) in layout.planes.iter().zip(&self.layers) {
            let (head, tail) = output.split_at_mut(plane.bytes);
            capture_f32_plane(&layer.as_ref().unwrap().values, head)?;
            output = tail;
        }
        Ok(())
    }

    pub(crate) fn restore_active_snapshot(
        layout: &ActiveTapLayout,
        input: &[u8],
        device: &Device,
        position: usize,
        width: usize,
    ) -> Result<Self> {
        if input.len() != layout.serialized_bytes
            || position != layout.position
            || width != layout.width
        {
            candle_core::bail!("active DSpark tap restore layout does not match");
        }
        let mut taps = Self::default();
        let mut input = input;
        for (plane, layer) in layout.planes.iter().zip(&mut taps.layers) {
            let (head, tail) = input.split_at(plane.bytes);
            let values = restore_f32_plane((plane.rows, width), head, device)?;
            *layer = Some(TapRows {
                start: plane.start,
                values,
            });
            input = tail;
        }
        Ok(taps)
    }
}

fn too_large() -> Error {
    Error::msg("active DSpark tap snapshot is too large")
}

#[cfg(test)]
impl DsparkTaps {
    pub(crate) fn active_snapshot_test_fixture(
        position: usize,
        width: usize,
        device: &Device,
    ) -> Result<Self> {
        use candle_core::Tensor;

        const RAW_BITS: [u32; 5] = [
            0x7fc0_1234,
            0x8000_0000,
            0x0000_0001,
            0x3eaa_aaab,
            0xff80_0000,
        ];
        let mut taps = Self::default();
        for (index, layer) in taps.layers.iter_mut().enumerate() {
            let rows = position.min(RETAIN_ROWS - index);
            let values = (0..(rows + 1) * width)
                .map(|i| f32::from_bits(RAW_BITS[(i + i / width + index) % RAW_BITS.len()]))
                .collect();
            let values = Tensor::from_vec(values, (rows + 1, width), device)?.narrow(0, 1, rows)?;
            *layer = Some(TapRows {
                start: position - rows,
                values,
            });
        }
        Ok(taps)
    }
}
