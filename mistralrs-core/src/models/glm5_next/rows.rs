//! What the row-wise blocks of passes of two to eight rows (batched decode, speculative verification) run, and the
//! reduction-order facts their bit-equality with single-row steps rests on.

pub use super::tuning::KdaStep;

#[cfg(test)]
mod tests {
    use super::*;

    const WARP: usize = 32;
    const SEED: u64 = 0x726f_7773_2d68_6332;
    const TRIALS: usize = 64;
    // Vector widths `reduce_scatter<DN>` of glm5_next_mhc.cu takes for row tiles of 1, 2, 4 and 8.
    const SCATTER_WIDTHS: [usize; 4] = [4, 8, 16, 32];

    struct Lcg(u64);

    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
            (unit - 0.5) * 2048.0
        }
    }

    // The warp sum the kernels' xor butterfly forms: masks 16, 8, 4, 2, 1, every lane adding its partner's value.
    fn xor_tree(lanes: &[f32; WARP]) -> f32 {
        let mut v = *lanes;
        let mut mask = WARP / 2;
        while mask > 0 {
            let prev = v;
            for (lane, slot) in v.iter_mut().enumerate() {
                *slot = prev[lane] + prev[lane ^ mask];
            }
            mask /= 2;
        }
        v[0]
    }

    // `reduce_scatter<N>` of glm5_next_mhc.cu on a warp of N-vectors: lane l ends with the sum of element l % N.
    fn reduce_scatter(mut v: Vec<[f32; WARP]>) -> [f32; WARP] {
        let n = v.len();
        let mut mask = WARP / 2;
        while mask >= n {
            for column in v.iter_mut() {
                let prev = *column;
                for (lane, slot) in column.iter_mut().enumerate() {
                    *slot = prev[lane] + prev[lane ^ mask];
                }
            }
            mask /= 2;
        }
        let mut width = n;
        while width > 1 {
            let half = width / 2;
            let mut out = vec![[0f32; WARP]; half];
            for (i, column) in out.iter_mut().enumerate() {
                for (lane, slot) in column.iter_mut().enumerate() {
                    let hi = lane & half != 0;
                    let partner_hi = (lane ^ half) & half != 0;
                    let keep = if hi { v[i + half][lane] } else { v[i][lane] };
                    let sent = if partner_hi {
                        v[i][lane ^ half]
                    } else {
                        v[i + half][lane ^ half]
                    };
                    *slot = keep + sent;
                }
            }
            v = out;
            width = half;
        }
        v[0]
    }

    #[test]
    fn kda_step_labels_round_trip() {
        for step in [KdaStep::Legacy, KdaStep::Pinned] {
            assert_eq!(step.label().parse::<KdaStep>(), Ok(step));
            assert_eq!(step.to_string(), step.label());
        }
        assert_eq!(" pinned ".parse::<KdaStep>(), Ok(KdaStep::Pinned));
        assert!("fused".parse::<KdaStep>().is_err());
        assert!("".parse::<KdaStep>().is_err());
    }

    #[test]
    fn the_declared_default_keeps_the_legacy_kda_step() {
        assert_eq!(KdaStep::default(), KdaStep::Legacy);
        assert_eq!(
            crate::models::glm5_next::tuning::Glm5NextTuning::default().kda_step,
            KdaStep::Legacy
        );
    }

    // The mHC boundary's split-K partial of one (row, fn row) pair sits at a different index of a wider vector when
    // more rows share a tile; its bits must not depend on that index or on the width.
    #[test]
    fn mhc_reduce_scatter_sum_does_not_depend_on_tile_width() {
        let mut rng = Lcg(SEED);
        for _ in 0..TRIALS {
            let mut values = [0f32; WARP];
            for v in &mut values {
                *v = rng.next_f32();
            }
            let want = xor_tree(&values).to_bits();
            for width in SCATTER_WIDTHS {
                for index in 0..width {
                    let mut v = vec![[0f32; WARP]; width];
                    for (i, column) in v.iter_mut().enumerate() {
                        for slot in column.iter_mut() {
                            *slot = if i == index { 0.0 } else { rng.next_f32() };
                        }
                    }
                    v[index] = values;
                    let got = reduce_scatter(v);
                    for (lane, sum) in got.iter().enumerate() {
                        if lane % width == index {
                            assert_eq!(
                                sum.to_bits(),
                                want,
                                "width {width} index {index} lane {lane}"
                            );
                        }
                    }
                }
            }
        }
    }
}
