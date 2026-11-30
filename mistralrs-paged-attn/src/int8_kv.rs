use candle_core::{DType, Result, Tensor};

pub const INT8_KV_HEAD_DIM: usize = 256;
pub const INT8_KV_GROUP_SIZE: usize = 64;
pub const INT8_KV_GROUPS: usize = INT8_KV_HEAD_DIM / INT8_KV_GROUP_SIZE;
pub const INT8_KV_BLOCK_SIZE: usize = 32;
pub const INT8_KV_SCALE_OFFSET: usize = INT8_KV_HEAD_DIM;
pub const INT8_KV_ROW_BYTES: usize = INT8_KV_HEAD_DIM + INT8_KV_GROUPS * size_of::<half::f16>();
pub const INT8_KV_PARTITION_SIZE: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedInt8KvLayout {
    pub pages: usize,
    pub heads: usize,
}

impl PackedInt8KvLayout {
    pub fn shape(self) -> (usize, usize, usize, usize) {
        (
            self.pages,
            self.heads,
            INT8_KV_BLOCK_SIZE,
            INT8_KV_ROW_BYTES,
        )
    }

    pub fn validate(key: &Tensor, value: &Tensor) -> Result<Self> {
        let (pages, heads, block, row) = key.dims4()?;
        if key.dtype() != DType::U8
            || value.dtype() != DType::U8
            || value.dims() != key.dims()
            || block != INT8_KV_BLOCK_SIZE
            || row != INT8_KV_ROW_BYTES
            || heads == 0
            || !key.is_contiguous()
            || !value.is_contiguous()
            || !key
                .layout()
                .start_offset()
                .is_multiple_of(size_of::<half::f16>())
            || !value
                .layout()
                .start_offset()
                .is_multiple_of(size_of::<half::f16>())
            || !key.device().same_device(value.device())
        {
            candle_core::bail!(
                "I8G64 KV requires matching packed U8 [pages, heads, 32, 264] caches"
            );
        }
        Ok(Self { pages, heads })
    }

    pub fn row_offset(self, page: usize, head: usize, token: usize) -> usize {
        ((page * self.heads + head) * INT8_KV_BLOCK_SIZE + token) * INT8_KV_ROW_BYTES
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use candle_core::Device;
    use half::f16;

    const QUANT_MAX: f32 = 127.0;
    const MIN_SCALE: f32 = 0.000_000_059_604_645;
    const ERROR_MARGIN: f32 = 0.001;

    pub(crate) fn encode(row: &[f16; INT8_KV_HEAD_DIM]) -> [u8; INT8_KV_ROW_BYTES] {
        let mut out = [0u8; INT8_KV_ROW_BYTES];
        for group in 0..INT8_KV_GROUPS {
            let start = group * INT8_KV_GROUP_SIZE;
            let values = &row[start..start + INT8_KV_GROUP_SIZE];
            let amax = values
                .iter()
                .map(|x| x.to_f32().abs())
                .fold(0.0f32, f32::max);
            let scale = f16::from_f32((amax / QUANT_MAX).max(MIN_SCALE));
            let offset = INT8_KV_SCALE_OFFSET + group * size_of::<f16>();
            out[offset..offset + size_of::<f16>()].copy_from_slice(&scale.to_bits().to_ne_bytes());
            for (index, value) in values.iter().enumerate() {
                out[start + index] = (value.to_f32() / scale.to_f32())
                    .round_ties_even()
                    .clamp(-QUANT_MAX, QUANT_MAX) as i8 as u8;
            }
        }
        out
    }

    pub(crate) fn decode(row: &[u8; INT8_KV_ROW_BYTES], dim: usize) -> f16 {
        let offset = INT8_KV_SCALE_OFFSET + dim / INT8_KV_GROUP_SIZE * size_of::<f16>();
        let scale = f16::from_bits(u16::from_ne_bytes([row[offset], row[offset + 1]]));
        f16::from_f32(
            ((row[dim] as i8 as f32) * scale.to_f32()).clamp(f16::MIN.to_f32(), f16::MAX.to_f32()),
        )
    }

    #[test]
    fn packed_quantization_ties_are_even_with_stored_half_scale() {
        let mut row = [f16::ZERO; INT8_KV_HEAD_DIM];
        row[0] = f16::from_f32(63.5);
        for (index, value) in [0.25, 0.75, -0.25, -0.75].into_iter().enumerate() {
            row[index + 1] = f16::from_f32(value);
        }
        row[5] = f16::from_bits(f16::from_f32(0.25).to_bits() - 1);
        row[6] = f16::from_bits(f16::from_f32(0.25).to_bits() + 1);
        let packed = encode(&row);
        assert_eq!(
            packed[1..7].iter().map(|x| *x as i8).collect::<Vec<_>>(),
            [0, 2, 0, -2, 0, 1]
        );
    }

    #[test]
    fn packed_scale_rounding_handles_zero_tiny_and_saturation() {
        let mut input = [f16::ZERO; INT8_KV_HEAD_DIM];
        input[INT8_KV_GROUP_SIZE] = f16::from_bits(1);
        input[INT8_KV_GROUP_SIZE + 1] = f16::from_bits(0x8001);
        input[INT8_KV_GROUP_SIZE * 2] = f16::MAX;
        input[INT8_KV_GROUP_SIZE * 2 + 1] = f16::MIN;
        for dim in INT8_KV_GROUP_SIZE * 3..INT8_KV_HEAD_DIM {
            input[dim] = f16::from_f32((dim as f32 - 220.0) * 0.03125);
        }
        let packed = encode(&input);
        assert!(packed[..INT8_KV_GROUP_SIZE].iter().all(|&x| x == 0));
        assert_eq!(
            decode(&packed, INT8_KV_GROUP_SIZE),
            input[INT8_KV_GROUP_SIZE]
        );
        assert_eq!(
            decode(&packed, INT8_KV_GROUP_SIZE + 1),
            input[INT8_KV_GROUP_SIZE + 1]
        );
        assert_eq!(packed[INT8_KV_GROUP_SIZE * 2] as i8, 127);
        assert_eq!(packed[INT8_KV_GROUP_SIZE * 2 + 1] as i8, -127);
        for dim in 0..INT8_KV_HEAD_DIM {
            let offset = INT8_KV_SCALE_OFFSET + dim / INT8_KV_GROUP_SIZE * size_of::<f16>();
            let scale =
                f16::from_bits(u16::from_ne_bytes([packed[offset], packed[offset + 1]])).to_f32();
            let tolerance = scale * 0.6 + input[dim].to_f32().abs() * ERROR_MARGIN;
            assert!((decode(&packed, dim).to_f32() - input[dim].to_f32()).abs() <= tolerance);
        }
    }

    #[test]
    fn physical_page_copy_retains_scales_and_fragmented_row_identity() -> Result<()> {
        let layout = PackedInt8KvLayout { pages: 5, heads: 2 };
        let bytes_per_page = layout.heads * INT8_KV_BLOCK_SIZE * INT8_KV_ROW_BYTES;
        let mut storage = vec![0u8; layout.pages * bytes_per_page];
        for (page, magnitude) in [(3, 0.1f32), (1, 11.0)] {
            for head in 0..layout.heads {
                for token in 0..INT8_KV_BLOCK_SIZE {
                    let row = [f16::from_f32(magnitude + head as f32 + token as f32 * 0.01);
                        INT8_KV_HEAD_DIM];
                    let start = layout.row_offset(page, head, token);
                    storage[start..start + INT8_KV_ROW_BYTES].copy_from_slice(&encode(&row));
                }
            }
        }
        let source = storage[3 * bytes_per_page..4 * bytes_per_page].to_vec();
        storage[4 * bytes_per_page..5 * bytes_per_page].copy_from_slice(&source);
        assert_eq!(&storage[4 * bytes_per_page..5 * bytes_per_page], source);
        let old = layout.row_offset(1, 1, 7);
        let replacement = encode(&[f16::from_f32(-2.5); INT8_KV_HEAD_DIM]);
        storage[old..old + INT8_KV_ROW_BYTES].copy_from_slice(&replacement);
        assert_eq!(&storage[old..old + INT8_KV_ROW_BYTES], replacement);
        let key = Tensor::from_vec(storage.clone(), layout.shape(), &Device::Cpu)?;
        let value = Tensor::from_vec(storage, layout.shape(), &Device::Cpu)?;
        assert_eq!(PackedInt8KvLayout::validate(&key, &value)?, layout);
        Ok(())
    }

    #[test]
    fn cuda_format_constants_match_rust_contract() {
        let header = include_str!("cuda/v100/int8_kv.cuh");
        for (name, value) in [
            ("HEAD_DIM", INT8_KV_HEAD_DIM),
            ("GROUP_SIZE", INT8_KV_GROUP_SIZE),
            ("BLOCK_SIZE", INT8_KV_BLOCK_SIZE),
            ("ROW_BYTES", INT8_KV_ROW_BYTES),
            ("PARTITION_SIZE", INT8_KV_PARTITION_SIZE),
        ] {
            assert!(header.contains(&format!("{name} = {value};")));
        }
    }
}
