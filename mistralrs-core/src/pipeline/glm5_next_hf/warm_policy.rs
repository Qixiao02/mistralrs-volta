use std::sync::OnceLock;

use super::options::DEFAULT_SHARED_ROWS;
use crate::models::glm5_next::drafter::WINDOW;

pub const MIXED_PREFILL_ROWS_ENV: &str = "GLM5_MIXED_PREFILL_ROWS";
pub const DEFAULT_MIXED_PREFILL_ROWS: usize = 2048;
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

pub fn mixed_chunk_step_with_override(
    ctx: MixedChunkCtx,
    env_override: Option<usize>,
    pipelined_step: impl FnOnce(usize, usize, usize) -> usize,
) -> usize {
    let rem = ctx.len.saturating_sub(ctx.cur);
    if rem == 0 {
        return 0;
    }
    if ctx.decoding > 0 {
        let limit = resolve_mixed_prefill_limit(
            ctx.pass_rows,
            ctx.shared_rows,
            ctx.state_chunk_rows,
            env_override,
        );
        return rem.min(limit);
    }
    let limit = ctx
        .state_chunk_rows
        .min(ctx.pass_rows)
        .max(MIN_MIXED_PREFILL_ROWS);
    if ctx.pipelined {
        pipelined_step(ctx.cur, rem, limit)
    } else {
        rem.min(limit)
    }
}

pub fn mixed_chunk_step(
    ctx: MixedChunkCtx,
    pipelined_step: impl FnOnce(usize, usize, usize) -> usize,
) -> usize {
    mixed_chunk_step_with_override(ctx, configured_mixed_prefill_rows(), pipelined_step)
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
}
