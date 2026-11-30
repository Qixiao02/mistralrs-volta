use half::f16;

pub(super) fn value_at(dtype: u32, b: &[u8], p: usize) -> f32 {
    let half_at = |offset| f16::from_bits(u16::from_le_bytes([b[offset], b[offset + 1]])).to_f32();
    if dtype == 14 {
        let group = p / 128;
        let quarter = (p % 128) / 32;
        let lane = p % 32;
        let low = (b[group * 64 + lane + (quarter % 2) * 32] >> (4 * (quarter / 2))) & 15;
        let high = (b[128 + group * 32 + lane] >> (2 * quarter)) & 3;
        let code = (low | (high << 4)) as i32 - 32;
        let scale = b[192 + group * 8 + quarter * 2 + lane / 16] as i8;
        return (half_at(208) * scale as f32) * code as f32;
    }
    let group = p / 32;
    let (scale, min) = if group < 4 {
        (b[4 + group] & 63, b[8 + group] & 63)
    } else {
        (
            (b[8 + group] & 15) | ((b[group] >> 6) << 4),
            (b[8 + group] >> 4) | ((b[4 + group] >> 6) << 4),
        )
    };
    let data = if dtype == 12 { 16 } else { 48 };
    let mut code = (b[data + (p / 64) * 32 + p % 32] >> (4 * ((p % 64) / 32))) & 15;
    if dtype == 13 {
        code |= ((b[16 + p % 32] >> group) & 1) << 4;
    }
    ((half_at(0) * scale as f32) * code as f32) - (half_at(2) * min as f32)
}
