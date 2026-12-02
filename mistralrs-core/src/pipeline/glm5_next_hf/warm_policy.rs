use std::sync::OnceLock;

use super::options::DEFAULT_SHARED_ROWS;
use crate::models::glm5_next::drafter::WINDOW;

pub const MIXED_PREFILL_ROWS_ENV: &str = "GLM5_MIXED_PREFILL_ROWS";
pub const DEFAULT_MIXED_PREFILL_ROWS: usize = 2048;
pub const PP_ADAPTIVE_CHUNK_ENV: &str = "GLM5_PP_ADAPTIVE_CHUNK";
pub const PP_ADAPTIVE_SHORT_PROMPT_MAX_TOKENS: usize = 16_384;
pub const PP_ADAPTIVE_SHORT_CHUNK_ROWS: usize = 2048;
const MIN_MIXED_PREFILL_ROWS: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixedChunkCtx {
    pub pass_rows: usize,
    pub shared_rows: usize,
    pub state_chunk_rows: usize,
    pub cur: usize,
    pub len: usize,
    pub decoding: usize,
    pub pipelined: bool,
}

pub fn configured_mixed_prefill_rows() -> Option<usize> {
    static PARSED: OnceLock<Option<usize>> = OnceLock::new();
    *PARSED.get_or_init(|| {
        let raw = std::env::var(MIXED_PREFILL_ROWS_ENV).ok()?;
        parse_mixed_prefill_rows(&raw)
    })
}

pub fn parse_pp_adaptive_chunk(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .is_some_and(|v| matches!(v, "1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES"))
}

pub fn configured_pp_adaptive_chunk() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_pp_adaptive_chunk(std::env::var(PP_ADAPTIVE_CHUNK_ENV).ok().as_deref())
    })
}

// Cap short PP2 prompts (<=16K) to 2048-row microbatches to halve fill/drain pipeline bubbles.
pub fn apply_pp_adaptive_chunk_limit(
    limit: usize,
    len: usize,
    pipelined: bool,
    adaptive: bool,
) -> usize {
    if pipelined && adaptive && len <= PP_ADAPTIVE_SHORT_PROMPT_MAX_TOKENS {
        limit
            .min(PP_ADAPTIVE_SHORT_CHUNK_ROWS)
            .max(MIN_MIXED_PREFILL_ROWS)
    } else {
        limit
    }
}

pub fn parse_mixed_prefill_rows(raw: &str) -> Option<usize> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed
        .parse::<usize>()
        .ok()
        .filter(|&rows| rows >= MIN_MIXED_PREFILL_ROWS)
}

pub fn resolve_mixed_prefill_limit(
    pass_rows: usize,
    shared_rows: usize,
    state_chunk_rows: usize,
    env_override: Option<usize>,
) -> usize {
    let cap = state_chunk_rows.min(pass_rows).max(MIN_MIXED_PREFILL_ROWS);
    if let Some(override_rows) = env_override {
        return cap.min(override_rows.max(MIN_MIXED_PREFILL_ROWS));
    }
    // Default shared_rows (1024) unlocks 2048-row warm_ahead and mixed chunks when state budget fits.
    if shared_rows == DEFAULT_SHARED_ROWS && cap >= DEFAULT_MIXED_PREFILL_ROWS {
        return cap.min(DEFAULT_MIXED_PREFILL_ROWS);
    }
    cap.min(shared_rows.max(MIN_MIXED_PREFILL_ROWS))
}

pub fn mixed_chunk_step_with_opts(
    ctx: MixedChunkCtx,
    env_override: Option<usize>,
    adaptive_pp_chunk: bool,
    pipelined_step: impl FnOnce(usize, usize, usize) -> usize,
) -> usize {
    let rem = ctx.len.saturating_sub(ctx.cur);
    if rem == 0 {
        return 0;
    }
    if ctx.decoding > 0 {
        let limit = apply_pp_adaptive_chunk_limit(
            resolve_mixed_prefill_limit(
                ctx.pass_rows,
                ctx.shared_rows,
                ctx.state_chunk_rows,
                env_override,
            ),
            ctx.len,
            ctx.pipelined,
            adaptive_pp_chunk,
        );
        return rem.min(limit);
    }
    let limit = apply_pp_adaptive_chunk_limit(
        ctx.state_chunk_rows
            .min(ctx.pass_rows)
            .max(MIN_MIXED_PREFILL_ROWS),
        ctx.len,
        ctx.pipelined,
        adaptive_pp_chunk,
    );
    if ctx.pipelined {
        pipelined_step(ctx.cur, rem, limit)
    } else {
        rem.min(limit)
    }
}

#[cfg(test)]
pub fn mixed_chunk_step_with_override(
    ctx: MixedChunkCtx,
    env_override: Option<usize>,
    pipelined_step: impl FnOnce(usize, usize, usize) -> usize,
) -> usize {
    mixed_chunk_step_with_opts(ctx, env_override, false, pipelined_step)
}

pub fn mixed_chunk_step(
    ctx: MixedChunkCtx,
    pipelined_step: impl FnOnce(usize, usize, usize) -> usize,
) -> usize {
    mixed_chunk_step_with_opts(
        ctx,
        configured_mixed_prefill_rows(),
        configured_pp_adaptive_chunk(),
        pipelined_step,
    )
}

pub fn can_plan_ahead_chunk(start: usize, step: usize, len: usize, spec_active: bool) -> bool {
    if step == 0 || start + step >= len {
        return false;
    }
    if spec_active && start + step > len.saturating_sub(WINDOW) {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const PASS_4096: usize = 4096;
    const STATE_4096: usize = 4096;
    const STATE_2048: usize = 2048;
    const STATE_1024: usize = 1024;
    const CUSTOM_SHARED_512: usize = 512;
    const CUSTOM_SHARED_3: usize = 3;

    #[test]
    fn default_shared_rows_unlocks_2048_when_limit_allows() {
        assert_eq!(
            resolve_mixed_prefill_limit(PASS_4096, DEFAULT_SHARED_ROWS, STATE_4096, None),
            DEFAULT_MIXED_PREFILL_ROWS
        );
        assert_eq!(
            resolve_mixed_prefill_limit(PASS_4096, DEFAULT_SHARED_ROWS, STATE_2048, None),
            DEFAULT_MIXED_PREFILL_ROWS
        );
    }

    #[test]
    fn tight_state_or_pass_budget_stays_below_2048() {
        assert_eq!(
            resolve_mixed_prefill_limit(PASS_4096, DEFAULT_SHARED_ROWS, STATE_1024, None),
            STATE_1024
        );
        assert_eq!(
            resolve_mixed_prefill_limit(STATE_1024, DEFAULT_SHARED_ROWS, STATE_4096, None),
            STATE_1024
        );
    }

    #[test]
    fn explicit_chunk_shared_option_is_preserved_without_env_override() {
        assert_eq!(
            resolve_mixed_prefill_limit(PASS_4096, CUSTOM_SHARED_512, STATE_4096, None),
            CUSTOM_SHARED_512
        );
        assert_eq!(
            resolve_mixed_prefill_limit(5, CUSTOM_SHARED_3, 5, None),
            CUSTOM_SHARED_3
        );
        assert_eq!(
            resolve_mixed_prefill_limit(PASS_4096, PASS_4096, STATE_2048, None),
            STATE_2048
        );
    }

    #[test]
    fn env_override_takes_precedence_and_clamps_to_state_cap() {
        assert_eq!(parse_mixed_prefill_rows("2048"), Some(2048));
        assert_eq!(parse_mixed_prefill_rows(" 1536 "), Some(1536));
        assert_eq!(parse_mixed_prefill_rows("0"), None);
        assert_eq!(parse_mixed_prefill_rows("invalid"), None);
        assert_eq!(parse_mixed_prefill_rows(""), None);

        assert_eq!(
            resolve_mixed_prefill_limit(PASS_4096, CUSTOM_SHARED_512, STATE_4096, Some(2048)),
            2048
        );
        assert_eq!(
            resolve_mixed_prefill_limit(PASS_4096, DEFAULT_SHARED_ROWS, STATE_4096, Some(4096)),
            4096
        );
        assert_eq!(
            resolve_mixed_prefill_limit(PASS_4096, DEFAULT_SHARED_ROWS, STATE_2048, Some(4096)),
            STATE_2048
        );
        assert_eq!(
            resolve_mixed_prefill_limit(PASS_4096, DEFAULT_SHARED_ROWS, STATE_4096, Some(1024)),
            1024
        );
    }

    #[test]
    fn mixed_chunk_step_halves_chunk_count_under_active_decode() {
        let prompt_len = 8192;
        let mut cur = 0;
        let mut chunks = Vec::new();
        while cur < prompt_len {
            let step = mixed_chunk_step_with_override(
                MixedChunkCtx {
                    pass_rows: PASS_4096,
                    shared_rows: DEFAULT_SHARED_ROWS,
                    state_chunk_rows: STATE_4096,
                    cur,
                    len: prompt_len,
                    decoding: 2,
                    pipelined: true,
                },
                None,
                |_, rem, limit| rem.min(limit),
            );
            chunks.push(step);
            cur += step;
        }
        assert_eq!(chunks, vec![2048, 2048, 2048, 2048]);
    }

    #[test]
    fn mixed_chunk_step_uses_pipelined_ramp_only_when_not_decoding() {
        let step_idle = mixed_chunk_step_with_override(
            MixedChunkCtx {
                pass_rows: PASS_4096,
                shared_rows: DEFAULT_SHARED_ROWS,
                state_chunk_rows: STATE_4096,
                cur: 0,
                len: 8192,
                decoding: 0,
                pipelined: true,
            },
            None,
            |cur, rem, limit| {
                assert_eq!((cur, rem, limit), (0, 8192, 4096));
                1024
            },
        );
        assert_eq!(step_idle, 1024);
    }

    #[test]
    fn explicit_chunk_shared_4096_is_preserved_for_8k_pass_budget() {
        const PASS_8192: usize = 8192;
        assert_eq!(
            resolve_mixed_prefill_limit(PASS_8192, PASS_4096, PASS_8192, None),
            PASS_4096
        );
        let step = mixed_chunk_step_with_override(
            MixedChunkCtx {
                pass_rows: PASS_8192,
                shared_rows: PASS_4096,
                state_chunk_rows: PASS_8192,
                cur: 0,
                len: 16_384,
                decoding: 1,
                pipelined: false,
            },
            None,
            |_, rem, limit| rem.min(limit),
        );
        assert_eq!(step, PASS_4096);
    }

    #[test]
    fn plan_ahead_guards_final_chunk_and_drafter_window() {
        assert!(can_plan_ahead_chunk(0, 2048, 6000, false));
        assert!(can_plan_ahead_chunk(0, 2048, 6000, true));
        assert!(!can_plan_ahead_chunk(4096, 2048, 6144, false));
        assert!(!can_plan_ahead_chunk(
            2048,
            2048,
            2048 + 2048 + WINDOW - 1,
            true
        ));
        assert!(can_plan_ahead_chunk(2048, 2048, 2048 + 2048 + WINDOW, true));
    }

    #[test]
    fn pp_adaptive_chunk_caps_short_pp2_prompts_to_2048_and_preserves_long_and_htp8() {
        const PASS_8192: usize = 8192;
        assert!(!parse_pp_adaptive_chunk(None));
        assert!(!parse_pp_adaptive_chunk(Some("0")));
        assert!(parse_pp_adaptive_chunk(Some("1")));
        assert!(parse_pp_adaptive_chunk(Some("true")));
        assert!(parse_pp_adaptive_chunk(Some("on")));

        // Short PP2 prompt (<=16K) caps both idle and mixed limits to 2048 to halve bubbles.
        let mut seen_limit = 0usize;
        let step_short_idle = mixed_chunk_step_with_opts(
            MixedChunkCtx {
                pass_rows: PASS_8192,
                shared_rows: PASS_4096,
                state_chunk_rows: PASS_8192,
                cur: 1024,
                len: 15_000,
                decoding: 0,
                pipelined: true,
            },
            None,
            true,
            |_, rem, limit| {
                seen_limit = limit;
                rem.min(limit)
            },
        );
        assert_eq!(seen_limit, PP_ADAPTIVE_SHORT_CHUNK_ROWS);
        assert_eq!(step_short_idle, PP_ADAPTIVE_SHORT_CHUNK_ROWS);

        let step_short_mixed = mixed_chunk_step_with_opts(
            MixedChunkCtx {
                pass_rows: PASS_8192,
                shared_rows: PASS_4096,
                state_chunk_rows: PASS_8192,
                cur: 0,
                len: PP_ADAPTIVE_SHORT_PROMPT_MAX_TOKENS,
                decoding: 1,
                pipelined: true,
            },
            None,
            true,
            |_, rem, limit| rem.min(limit),
        );
        assert_eq!(step_short_mixed, PP_ADAPTIVE_SHORT_CHUNK_ROWS);

        // Long PP2 prompts (>16K) and non-pipelined HTP8 prompts keep full 4096/8192 chunks.
        let step_long_pp2 = mixed_chunk_step_with_opts(
            MixedChunkCtx {
                pass_rows: PASS_8192,
                shared_rows: PASS_4096,
                state_chunk_rows: PASS_8192,
                cur: 0,
                len: 32_768,
                decoding: 1,
                pipelined: true,
            },
            None,
            true,
            |_, rem, limit| rem.min(limit),
        );
        assert_eq!(step_long_pp2, PASS_4096);

        let step_short_htp8 = mixed_chunk_step_with_opts(
            MixedChunkCtx {
                pass_rows: PASS_8192,
                shared_rows: PASS_4096,
                state_chunk_rows: PASS_8192,
                cur: 0,
                len: 15_000,
                decoding: 1,
                pipelined: false,
            },
            None,
            true,
            |_, rem, limit| rem.min(limit),
        );
        assert_eq!(step_short_htp8, PASS_4096);
    }
}
