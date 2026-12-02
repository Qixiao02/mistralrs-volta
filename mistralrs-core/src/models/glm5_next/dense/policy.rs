//! Which dense projections of the GLM-5.3 decode path read 8-bit weights, and which kernel a pass of few rows takes.

use crate::models::glm5_next::tuning::{
    attn_island_tp4_enabled, env_not_disabled, env_opt_in, DecodeRows, DenseW8, Glm5NextTuning,
};

pub const ATTN_TP4_DROP_FP16_ENV: &str = "GLM5_ATTN_TP4_DROP_FP16";

/// Most rows one pass of the dense decode kernels takes; longer passes are prefill and stay with the wrapped layer.
pub const MAX_PASS_ROWS: usize = 64;
/// Halves of one 16-byte weight vector of the f16 kernels, which take rows of a multiple of it.
pub const F16_VEC: usize = 8;
/// Columns of an 8-bit weight row that share one f16 scale.
pub const W8_GROUP: usize = 64;
/// Minimum pass rows routed to the SM70 mma.m8n8k4 tensor-core kernels under `DecodeRows::Fast`.
pub const TC_MIN_ROWS: usize = 4;
const F16_BYTES: usize = 2;
// From this many rows the multiply-adds bound a row-exact pass, and the tiled kernel converts each activation once.
const TILED_MIN_ROWS: usize = 4;

/// A dense projection of the decode path, named by what it feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DenseRole {
    /// The merged KDA input projection, q | k | v | b | f_a | g_a.
    KdaIn,
    KdaOut,
    /// KDA f_b and g_b, whose f16 weights the decode kernel reads itself.
    KdaLowRank,
    /// MLA q_a | kv_a | wk | k-pool gate | weights_proj; the last `index_rows` rows feed the index selection.
    MlaIn {
        index_rows: usize,
    },
    /// MLA q_b | wq_b; the last `index_rows` rows are the index queries.
    MlaQuery {
        index_rows: usize,
    },
    MlaOut,
    /// Gate, up or down of a dense MLP layer.
    Mlp,
    /// The shared expert, whose f16 weights the fused MoE decode block reads itself.
    SharedExpert,
    LmHead,
}

/// The switches a dense projection is built with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DenseMode {
    pub rows: DecodeRows,
    pub w8: DenseW8,
}

impl From<Glm5NextTuning> for DenseMode {
    fn from(tuning: Glm5NextTuning) -> Self {
        Self {
            rows: tuning.rows,
            w8: tuning.dense_w8,
        }
    }
}

/// Leading output rows of an `[n, k]` projection that decode passes read as 8-bit weights under `policy`. Rows that
/// feed discrete MLA index selection stay f16.
pub fn w8_rows(policy: DenseW8, role: DenseRole, n: usize, k: usize) -> usize {
    if !k.is_multiple_of(W8_GROUP) {
        return 0;
    }
    match (policy, role) {
        (DenseW8::Off, _) => 0,
        (DenseW8::Head | DenseW8::All, DenseRole::LmHead) => n,
        (DenseW8::Head, _) => 0,
        (
            DenseW8::All,
            DenseRole::KdaIn
            | DenseRole::KdaOut
            | DenseRole::KdaLowRank
            | DenseRole::MlaOut
            | DenseRole::Mlp
            | DenseRole::SharedExpert,
        ) => n,
        (DenseW8::All, DenseRole::MlaIn { index_rows } | DenseRole::MlaQuery { index_rows }) => {
            n.saturating_sub(index_rows)
        }
    }
}

pub fn resolve_attn_tp4_drop_fp16(raw: Option<&str>, attn_island_tp4: bool) -> bool {
    let trimmed = raw.map(str::trim).filter(|s| !s.is_empty());
    match trimmed {
        Some(v) if v.eq_ignore_ascii_case("auto") => attn_island_tp4,
        Some(_) if !env_not_disabled(trimmed) => false,
        Some(_) if env_opt_in(trimmed) => true,
        _ => attn_island_tp4,
    }
}

pub fn attn_tp4_drop_fp16_enabled() -> bool {
    resolve_attn_tp4_drop_fp16(
        std::env::var(ATTN_TP4_DROP_FP16_ENV).ok().as_deref(),
        attn_island_tp4_enabled(),
    )
}

/// Whether an 8-bit wrapped projection drops its fp16 weight copy after quantization.
pub fn drops_fp16_copy_for(
    policy: DenseW8,
    role: DenseRole,
    n: usize,
    k: usize,
    drop_attn_fp16: bool,
) -> bool {
    if policy != DenseW8::All || n == 0 || w8_rows(policy, role, n, k) != n {
        return false;
    }
    match role {
        DenseRole::LmHead => true,
        DenseRole::KdaIn | DenseRole::KdaOut | DenseRole::MlaOut => drop_attn_fp16,
        DenseRole::KdaLowRank
        | DenseRole::MlaIn { .. }
        | DenseRole::MlaQuery { .. }
        | DenseRole::Mlp
        | DenseRole::SharedExpert => false,
    }
}

/// Whether an 8-bit wrapped projection drops its fp16 weight copy under active process settings.
pub fn drops_fp16_copy(policy: DenseW8, role: DenseRole, n: usize, k: usize) -> bool {
    drops_fp16_copy_for(policy, role, n, k, attn_tp4_drop_fp16_enabled())
}

/// Device bytes of the 8-bit copy of `rows` rows of `k` columns: the values and one f16 scale per group.
pub const fn w8_bytes(rows: usize, k: usize) -> usize {
    rows * (k + k / W8_GROUP * F16_BYTES)
}

/// The f16 dense decode kernels: row-exact SIMT (`Lanes`, `Tiled`) and SM70 `mma.m8n8k4` tensor core (`TensorCore`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExactKernel {
    /// One output row per group of lanes, the layout of the single-row kernel.
    Lanes,
    /// Four output rows per group of lanes, which share each converted activation vector.
    Tiled,
    /// SM70 `mma.sync.m8n8k4` tensor-core GEMM with f32 accumulation.
    TensorCore,
}

/// Every row-exact f16 kernel, for tests and benches that compare them against single-row passes.
pub const EXACT_KERNELS: [ExactKernel; 2] = [ExactKernel::Lanes, ExactKernel::Tiled];

impl ExactKernel {
    /// The row-exact kernel a pass of `rows` rows takes.
    pub const fn for_rows(rows: usize) -> Self {
        if rows >= TILED_MIN_ROWS {
            Self::Tiled
        } else {
            Self::Lanes
        }
    }

    /// The f16 kernel a pass of `rows` rows takes under `mode_rows`.
    pub const fn for_mode(mode_rows: DecodeRows, rows: usize) -> Self {
        if matches!(mode_rows, DecodeRows::Fast) && rows >= TC_MIN_ROWS {
            Self::TensorCore
        } else {
            Self::for_rows(rows)
        }
    }
}

/// Which 8-bit weight kernel runs a decode pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum W8Kernel {
    /// Row-exact SIMT dot8 GEMV, fastest at `M = 1..3`.
    Gemv,
    /// SM70 `mma.sync.m8n8k4` tensor-core W8A16 GEMM for `M = 4..64`.
    TensorCore,
}

impl W8Kernel {
    pub const fn for_mode(mode_rows: DecodeRows, rows: usize) -> Self {
        if matches!(mode_rows, DecodeRows::Fast) && rows >= TC_MIN_ROWS {
            Self::TensorCore
        } else {
            Self::Gemv
        }
    }
}

/// How one pass through a projection computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensePass {
    /// The wrapped layer's own forward.
    Inner,
    /// The f16 weights on `ExactKernel`.
    Exact(ExactKernel),
    /// The leading rows from the 8-bit weights on `kernel`; rows kept f16 take `tail`.
    W8 { kernel: W8Kernel, tail: ExactKernel },
}

/// What the passes of one `[n, k]` projection do, fixed when the projection is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DensePlan {
    pub rows: DecodeRows,
    /// Leading output rows read as 8-bit weights.
    pub w8_rows: usize,
}

impl DensePlan {
    pub fn new(mode: DenseMode, role: DenseRole, n: usize, k: usize) -> Self {
        Self {
            rows: mode.rows,
            w8_rows: w8_rows(mode.w8, role, n, k),
        }
    }

    /// Whether every pass goes to the wrapped layer, so the projection needs no wrapper.
    pub fn is_passthrough(&self) -> bool {
        self.w8_rows == 0 && self.rows == DecodeRows::Fast
    }

    pub fn pass(&self, rows: usize) -> DensePass {
        if rows == 0 || rows > MAX_PASS_ROWS {
            return DensePass::Inner;
        }
        if self.w8_rows > 0 {
            return DensePass::W8 {
                kernel: W8Kernel::for_mode(self.rows, rows),
                tail: ExactKernel::for_mode(self.rows, rows),
            };
        }
        match self.rows {
            DecodeRows::Exact if rows > 1 => DensePass::Exact(ExactKernel::for_rows(rows)),
            DecodeRows::Exact | DecodeRows::Fast => DensePass::Inner,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HIDDEN: usize = 4096;
    const VOCAB_SHARD: usize = 38_720;
    const KDA_IN_ROWS: usize = 6416;
    const KDA_CONV: usize = 2048;
    const MLA_IN_ROWS: usize = 2336;
    const MLA_IN_INDEX_ROWS: usize = 288;
    const MLA_QUERY_ROWS: usize = 8192;
    const MLA_QUERY_INDEX_ROWS: usize = 4096;
    const Q_LORA: usize = 1536;
    const MLP_INTER: usize = 3072;
    const KV_BYTES_PER_TOKEN_LAYER: usize = 592;

    const EXACT_OFF: DenseMode = DenseMode {
        rows: DecodeRows::Exact,
        w8: DenseW8::Off,
    };

    fn all_rows(role: DenseRole, n: usize, k: usize) -> usize {
        w8_rows(DenseW8::All, role, n, k)
    }

    // The 8-bit copies one tensor-parallel rank of four holds for `kda` KDA layers, `mla` MLA layers, `mlp` dense MLP
    // layers and, with `head`, its vocabulary shard.
    fn stage_w8_bytes(kda: usize, mla: usize, mlp: usize, head: bool) -> usize {
        let kda_layer = w8_bytes(all_rows(DenseRole::KdaIn, KDA_IN_ROWS, HIDDEN), HIDDEN)
            + w8_bytes(all_rows(DenseRole::KdaOut, HIDDEN, KDA_CONV), KDA_CONV);
        let mla_in = DenseRole::MlaIn {
            index_rows: MLA_IN_INDEX_ROWS,
        };
        let mla_query = DenseRole::MlaQuery {
            index_rows: MLA_QUERY_INDEX_ROWS,
        };
        let mla_layer = w8_bytes(all_rows(mla_in, MLA_IN_ROWS, HIDDEN), HIDDEN)
            + w8_bytes(all_rows(mla_query, MLA_QUERY_ROWS, Q_LORA), Q_LORA)
            + w8_bytes(all_rows(DenseRole::MlaOut, HIDDEN, HIDDEN), HIDDEN);
        let mlp_layer = 2 * w8_bytes(all_rows(DenseRole::Mlp, MLP_INTER, HIDDEN), HIDDEN)
            + w8_bytes(all_rows(DenseRole::Mlp, HIDDEN, MLP_INTER), MLP_INTER);
        let head = if head {
            w8_bytes(all_rows(DenseRole::LmHead, VOCAB_SHARD, HIDDEN), HIDDEN)
        } else {
            0
        };
        kda * kda_layer + mla * mla_layer + mlp * mlp_layer + head
    }

    #[test]
    fn off_quantizes_nothing_and_head_only_the_output_head() {
        let roles = [
            DenseRole::KdaIn,
            DenseRole::KdaOut,
            DenseRole::KdaLowRank,
            DenseRole::MlaIn { index_rows: 288 },
            DenseRole::MlaQuery { index_rows: 4096 },
            DenseRole::MlaOut,
            DenseRole::Mlp,
            DenseRole::SharedExpert,
            DenseRole::LmHead,
        ];
        for role in roles {
            assert_eq!(w8_rows(DenseW8::Off, role, 4096, 4096), 0, "{role:?}");
            let head = if role == DenseRole::LmHead { 4096 } else { 0 };
            assert_eq!(w8_rows(DenseW8::Head, role, 4096, 4096), head, "{role:?}");
        }
    }

    #[test]
    fn all_keeps_selection_inputs_and_kernel_read_weights_f16() {
        assert_eq!(all_rows(DenseRole::KdaIn, KDA_IN_ROWS, HIDDEN), KDA_IN_ROWS);
        assert_eq!(all_rows(DenseRole::KdaOut, HIDDEN, KDA_CONV), HIDDEN);
        assert_eq!(all_rows(DenseRole::MlaOut, HIDDEN, HIDDEN), HIDDEN);
        assert_eq!(all_rows(DenseRole::Mlp, MLP_INTER, HIDDEN), MLP_INTER);
        assert_eq!(
            all_rows(DenseRole::LmHead, VOCAB_SHARD, HIDDEN),
            VOCAB_SHARD
        );
        assert_eq!(
            all_rows(
                DenseRole::MlaIn {
                    index_rows: MLA_IN_INDEX_ROWS
                },
                MLA_IN_ROWS,
                HIDDEN
            ),
            2048
        );
        assert_eq!(
            all_rows(
                DenseRole::MlaQuery {
                    index_rows: MLA_QUERY_INDEX_ROWS
                },
                MLA_QUERY_ROWS,
                Q_LORA
            ),
            4096
        );
        assert_eq!(all_rows(DenseRole::KdaLowRank, KDA_CONV, 128), KDA_CONV);
        assert_eq!(all_rows(DenseRole::SharedExpert, 512, HIDDEN), 512);
        assert_eq!(all_rows(DenseRole::SharedExpert, HIDDEN, 256), HIDDEN);
        assert_eq!(all_rows(DenseRole::KdaLowRank, KDA_CONV, 96), 0);
        assert_eq!(
            all_rows(DenseRole::MlaIn { index_rows: 9000 }, 2336, HIDDEN),
            0
        );
    }

    #[test]
    fn drops_fp16_copy_only_for_lm_head_under_all() {
        assert!(drops_fp16_copy(
            DenseW8::All,
            DenseRole::LmHead,
            VOCAB_SHARD,
            HIDDEN
        ));
        assert!(!drops_fp16_copy(
            DenseW8::Head,
            DenseRole::LmHead,
            VOCAB_SHARD,
            HIDDEN
        ));
        assert!(!drops_fp16_copy(
            DenseW8::Off,
            DenseRole::LmHead,
            VOCAB_SHARD,
            HIDDEN
        ));
        assert!(!drops_fp16_copy(
            DenseW8::All,
            DenseRole::LmHead,
            VOCAB_SHARD,
            100
        ));
        assert!(!drops_fp16_copy(
            DenseW8::All,
            DenseRole::SharedExpert,
            512,
            HIDDEN
        ));
        assert!(!drops_fp16_copy(
            DenseW8::All,
            DenseRole::KdaLowRank,
            KDA_CONV,
            128
        ));
    }

    #[test]
    fn rows_that_do_not_tile_into_scale_groups_stay_f16() {
        assert_eq!(all_rows(DenseRole::Mlp, 512, 2560 + 32), 0);
        assert_eq!(w8_rows(DenseW8::Head, DenseRole::LmHead, 512, 100), 0);
        assert_eq!(all_rows(DenseRole::Mlp, 512, 2560), 512);
    }

    #[test]
    fn exact_rows_leave_one_row_and_prefill_to_the_wrapped_layer() {
        let plan = DensePlan::new(EXACT_OFF, DenseRole::KdaIn, KDA_IN_ROWS, HIDDEN);
        assert!(!plan.is_passthrough());
        assert_eq!(plan.pass(0), DensePass::Inner);
        assert_eq!(plan.pass(1), DensePass::Inner);
        assert_eq!(plan.pass(2), DensePass::Exact(ExactKernel::Lanes));
        assert_eq!(plan.pass(3), DensePass::Exact(ExactKernel::Lanes));
        for rows in 4..=MAX_PASS_ROWS {
            assert_eq!(plan.pass(rows), DensePass::Exact(ExactKernel::Tiled));
        }
        assert_eq!(plan.pass(MAX_PASS_ROWS + 1), DensePass::Inner);
        assert_eq!(plan.pass(4096), DensePass::Inner);
    }

    #[test]
    fn fast_rows_without_8_bit_weights_need_no_wrapper() {
        let fast = DenseMode {
            rows: DecodeRows::Fast,
            w8: DenseW8::Off,
        };
        let plan = DensePlan::new(fast, DenseRole::KdaIn, KDA_IN_ROWS, HIDDEN);
        assert!(plan.is_passthrough());
        for rows in 0..=MAX_PASS_ROWS + 1 {
            assert_eq!(plan.pass(rows), DensePass::Inner);
        }
        let head = DenseMode {
            rows: DecodeRows::Fast,
            w8: DenseW8::Head,
        };
        assert!(DensePlan::new(head, DenseRole::KdaIn, KDA_IN_ROWS, HIDDEN).is_passthrough());
        assert!(!DensePlan::new(head, DenseRole::LmHead, VOCAB_SHARD, HIDDEN).is_passthrough());
    }

    #[test]
    fn eight_bit_rows_take_every_decode_pass_whatever_the_rows_switch() {
        for rows_mode in [DecodeRows::Exact, DecodeRows::Fast] {
            let mode = DenseMode {
                rows: rows_mode,
                w8: DenseW8::Head,
            };
            let plan = DensePlan::new(mode, DenseRole::LmHead, VOCAB_SHARD, HIDDEN);
            assert_eq!(plan.w8_rows, VOCAB_SHARD);
            for r in 1..TC_MIN_ROWS {
                assert_eq!(
                    plan.pass(r),
                    DensePass::W8 {
                        kernel: W8Kernel::Gemv,
                        tail: ExactKernel::Lanes,
                    }
                );
            }
            let want_kernel = if rows_mode == DecodeRows::Fast {
                W8Kernel::TensorCore
            } else {
                W8Kernel::Gemv
            };
            let want_tail = if rows_mode == DecodeRows::Fast {
                ExactKernel::TensorCore
            } else {
                ExactKernel::Tiled
            };
            for r in [4, 8, 16, 32, MAX_PASS_ROWS] {
                assert_eq!(
                    plan.pass(r),
                    DensePass::W8 {
                        kernel: want_kernel,
                        tail: want_tail,
                    }
                );
            }
            assert_eq!(plan.pass(MAX_PASS_ROWS + 1), DensePass::Inner);
        }
    }

    #[test]
    fn the_mode_follows_the_declared_tuning() {
        let tuning: Glm5NextTuning = "dense_w8=all,rows=exact".parse().unwrap();
        assert_eq!(
            DenseMode::from(tuning),
            DenseMode {
                rows: DecodeRows::Exact,
                w8: DenseW8::All
            }
        );
        let fast_all = DenseMode {
            rows: DecodeRows::Fast,
            w8: DenseW8::All,
        };
        let fast_off = DenseMode {
            rows: DecodeRows::Fast,
            w8: DenseW8::Off,
        };
        assert_eq!(DenseMode::from(Glm5NextTuning::default()), fast_all);
        assert_eq!(DenseMode::default(), fast_all);
        assert_eq!(DenseMode::from(Glm5NextTuning::BASELINE), fast_off);
    }

    #[test]
    fn the_8_bit_copies_of_the_pp2_tp4_stages() {
        assert_eq!(w8_bytes(1, 4096), 4224);
        let head_only = w8_bytes(VOCAB_SHARD, HIDDEN);
        assert_eq!(head_only, 163_553_280);
        let stage0 = stage_w8_bytes(18, 6, 3, false);
        let stage1 = stage_w8_bytes(16, 5, 0, true);
        assert_eq!(stage0, 954_961_920);
        assert_eq!(stage1, 897_785_856);
        assert_eq!(stage0 / (6 * KV_BYTES_PER_TOKEN_LAYER), 268_851);
        assert_eq!(stage1 / (5 * KV_BYTES_PER_TOKEN_LAYER), 303_306);
        assert_eq!(head_only / (5 * KV_BYTES_PER_TOKEN_LAYER), 55_254);
    }

    #[test]
    fn resolve_attn_tp4_drop_fp16_parses_overrides_and_defaults() {
        assert!(!resolve_attn_tp4_drop_fp16(None, false));
        assert!(resolve_attn_tp4_drop_fp16(None, true));
        assert!(!resolve_attn_tp4_drop_fp16(Some(""), false));
        assert!(resolve_attn_tp4_drop_fp16(Some("  "), true));
        assert!(!resolve_attn_tp4_drop_fp16(Some("auto"), false));
        assert!(resolve_attn_tp4_drop_fp16(Some("AUTO"), true));
        for off in ["0", "off", "OFF", "false", "FALSE", "no", " 0 "] {
            assert!(!resolve_attn_tp4_drop_fp16(Some(off), true), "{off}");
            assert!(!resolve_attn_tp4_drop_fp16(Some(off), false), "{off}");
        }
        for on in ["1", "on", "ON", "true", "TRUE", "yes", " 1 "] {
            assert!(resolve_attn_tp4_drop_fp16(Some(on), false), "{on}");
            assert!(resolve_attn_tp4_drop_fp16(Some(on), true), "{on}");
        }
    }

    #[test]
    fn drops_fp16_copy_for_reclaims_tp4_attention_weights() {
        const KDA_LAYERS: usize = 34;
        const MLA_LAYERS: usize = 11;

        for (role, n, k) in [
            (DenseRole::KdaIn, KDA_IN_ROWS, HIDDEN),
            (DenseRole::KdaOut, HIDDEN, KDA_CONV),
            (DenseRole::MlaOut, HIDDEN, HIDDEN),
        ] {
            assert!(
                !drops_fp16_copy_for(DenseW8::All, role, n, k, false),
                "{role:?}"
            );
            assert!(
                drops_fp16_copy_for(DenseW8::All, role, n, k, true),
                "{role:?}"
            );
            assert!(
                !drops_fp16_copy_for(DenseW8::Head, role, n, k, true),
                "{role:?}"
            );
            assert!(
                !drops_fp16_copy_for(DenseW8::Off, role, n, k, true),
                "{role:?}"
            );
            assert!(
                !drops_fp16_copy_for(DenseW8::All, role, n, k + 1, true),
                "{role:?}"
            );
            assert!(
                !drops_fp16_copy_for(DenseW8::All, role, 0, k, true),
                "{role:?}"
            );
        }

        // Roles read directly as f16 by decode kernels or keeping f16 index rows stay resident.
        for (role, n, k) in [
            (DenseRole::KdaLowRank, KDA_CONV, 128),
            (
                DenseRole::MlaIn {
                    index_rows: MLA_IN_INDEX_ROWS,
                },
                MLA_IN_ROWS,
                HIDDEN,
            ),
            (
                DenseRole::MlaQuery {
                    index_rows: MLA_QUERY_INDEX_ROWS,
                },
                MLA_QUERY_ROWS,
                Q_LORA,
            ),
            (DenseRole::Mlp, MLP_INTER, HIDDEN),
            (DenseRole::SharedExpert, 512, HIDDEN),
        ] {
            assert!(
                !drops_fp16_copy_for(DenseW8::All, role, n, k, true),
                "{role:?}"
            );
            assert!(
                !drops_fp16_copy_for(DenseW8::All, role, n, k, false),
                "{role:?}"
            );
        }

        // LmHead drops under DenseW8::All regardless of the attention toggle.
        assert!(drops_fp16_copy_for(
            DenseW8::All,
            DenseRole::LmHead,
            VOCAB_SHARD,
            HIDDEN,
            false
        ));
        assert!(drops_fp16_copy_for(
            DenseW8::All,
            DenseRole::LmHead,
            VOCAB_SHARD,
            HIDDEN,
            true
        ));

        let kda_in_fp16 = KDA_IN_ROWS * HIDDEN * F16_BYTES;
        let kda_out_fp16 = HIDDEN * KDA_CONV * F16_BYTES;
        let mla_out_fp16 = HIDDEN * HIDDEN * F16_BYTES;
        let gross_saved = KDA_LAYERS * (kda_in_fp16 + kda_out_fp16) + MLA_LAYERS * mla_out_fp16;
        assert_eq!(kda_in_fp16, 52_559_872);
        assert_eq!(kda_out_fp16, 16_777_216);
        assert_eq!(mla_out_fp16, 33_554_432);
        assert_eq!(gross_saved, 2_726_559_744);
        assert_eq!(gross_saved - kda_in_fp16, 2_673_999_872);
    }
}
