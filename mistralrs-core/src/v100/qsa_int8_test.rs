use candle_core::{Device, Result, Tensor};
use half::f16;
use mistralrs_paged_attn::int8_kv::{
    PackedInt8KvLayout, INT8_KV_BLOCK_SIZE, INT8_KV_GROUP_SIZE, INT8_KV_HEAD_DIM,
    INT8_KV_ROW_BYTES, INT8_KV_SCALE_OFFSET,
};
use mistralrs_paged_attn::{v100_int8_kv_write, V100Int8KvWrite};

pub(crate) struct QuantizedPages {
    pub key: Tensor,
    pub value: Tensor,
    pub reference_key: Tensor,
    pub reference_value: Tensor,
}

pub(crate) fn quantize_pages(key: &Tensor, value: &Tensor) -> Result<QuantizedPages> {
    let (pages, heads, block, dim) = key.dims4()?;
    assert_eq!((block, dim), (INT8_KV_BLOCK_SIZE, INT8_KV_HEAD_DIM));
    assert_eq!(key.dims(), value.dims());
    let key_host = key.contiguous()?.flatten_all()?.to_vec1::<f16>()?;
    let value_host = value.contiguous()?.flatten_all()?.to_vec1::<f16>()?;
    let mut slots = Vec::new();
    let mut keys = Vec::new();
    let mut values = Vec::new();
    for page in 0..pages {
        for token in 0..block {
            let live = (0..heads).all(|head| {
                let row = ((page * heads + head) * block + token) * dim;
                key_host[row..row + dim]
                    .iter()
                    .chain(&value_host[row..row + dim])
                    .all(|value| value.is_finite())
            });
            if live {
                slots.push((page * block + token) as i64);
                for head in 0..heads {
                    let row = ((page * heads + head) * block + token) * dim;
                    keys.extend_from_slice(&key_host[row..row + dim]);
                    values.extend_from_slice(&value_host[row..row + dim]);
                }
            }
        }
    }
    let mut poison = vec![0u8; pages * heads * block * INT8_KV_ROW_BYTES];
    for row in poison.chunks_exact_mut(INT8_KV_ROW_BYTES) {
        for scale in row[INT8_KV_SCALE_OFFSET..].chunks_exact_mut(size_of::<f16>()) {
            scale.copy_from_slice(&f16::NAN.to_bits().to_ne_bytes());
        }
    }
    let layout = PackedInt8KvLayout { pages, heads };
    let packed_key = Tensor::from_vec(poison.clone(), layout.shape(), key.device())?;
    let packed_value = Tensor::from_vec(poison, layout.shape(), key.device())?;
    let tokens = slots.len();
    v100_int8_kv_write(&V100Int8KvWrite {
        key: &Tensor::from_vec(keys, (tokens, heads, dim), key.device())?,
        value: &Tensor::from_vec(values, (tokens, heads, dim), key.device())?,
        key_cache: &packed_key,
        value_cache: &packed_value,
        slot_mapping: &Tensor::from_vec(slots, (tokens,), key.device())?,
    })?;
    let decode = |cache: &Tensor| -> Result<Tensor> {
        let bytes = cache.flatten_all()?.to_vec1::<u8>()?;
        let mut decoded = Vec::with_capacity(pages * heads * block * dim);
        for row in bytes.chunks_exact(INT8_KV_ROW_BYTES) {
            for (index, value) in row[..dim].iter().enumerate() {
                let offset = INT8_KV_SCALE_OFFSET + index / INT8_KV_GROUP_SIZE * size_of::<f16>();
                let scale = f16::from_bits(u16::from_ne_bytes([row[offset], row[offset + 1]]));
                decoded.push(f16::from_f32(
                    ((*value as i8 as f32) * scale.to_f32())
                        .clamp(f16::MIN.to_f32(), f16::MAX.to_f32()),
                ));
            }
        }
        Tensor::from_vec(decoded, (pages, heads, block, dim), &Device::Cpu)?.to_device(key.device())
    };
    Ok(QuantizedPages {
        reference_key: decode(&packed_key)?,
        reference_value: decode(&packed_value)?,
        key: packed_key,
        value: packed_value,
    })
}

#[test]
fn qsa_packed_header_matches_shared_layout_abi() {
    let header = include_str!("../cuda/v100/int8_kv_reader.cuh");
    for (name, value) in [
        ("HEAD_DIM", INT8_KV_HEAD_DIM),
        ("GROUP_SIZE", INT8_KV_GROUP_SIZE),
        ("BLOCK_SIZE", INT8_KV_BLOCK_SIZE),
    ] {
        assert!(header.contains(&format!("constexpr int {name} = {value};")));
    }
    assert_eq!(INT8_KV_SCALE_OFFSET, INT8_KV_HEAD_DIM);
    assert!(header.contains("constexpr int SCALE_OFFSET = HEAD_DIM;"));
    assert!(header.contains("constexpr int ROW_BYTES = HEAD_DIM + GROUPS * sizeof(__half);"));
    assert!(header.contains(&format!("static_assert(ROW_BYTES == {INT8_KV_ROW_BYTES}")));
}
