//! Incremental prompt-lookup drafting (PLD) and anti-thrash controller for hybrid GLM-5.3 speculation.

use std::{fmt, str::FromStr};

pub const PLD_KEY: &str = "pld";
pub const PLD_ENV: &str = "MISTRALRS_GLM5_PLD";

pub const MAX_INDEXED_TOKENS: usize = 131_072;
pub const MAX_PROBE_STEPS: usize = 8;
pub const DEFAULT_PLD_SPEC_K: usize = 7;
pub const MAX_PLD_SPEC_K: usize = 15;
pub const MIN_CONTINUATION_TOKENS: usize = 2;
pub const PREFERRED_CONTINUATION_TOKENS: usize = 3;
pub const COOLDOWN_ROUNDS: u8 = 8;
pub const LOW_ACCEPT_THRESHOLD: usize = 1;
pub const LOW_ACCEPT_STREAK_TRIGGER: u8 = 2;
pub const INVALID_DRAFT_TOKEN: u32 = u32::MAX;
pub const MAX_PLD_STATE_BYTES: usize = 2_621_440;

const MODE_AUTO: &str = "auto";
const MODE_ON: &str = "on";
const MODE_OFF: &str = "off";

const RING_MASK: usize = MAX_INDEXED_TOKENS - 1;
const BUCKET_COUNT: usize = 65_536;
const BUCKET_MASK: usize = BUCKET_COUNT - 1;
const EMPTY_POS: u32 = u32::MAX;
const COLD_CACHE_CAP: usize = 32;
const REBASE_LIMIT: u32 = u32::MAX - (MAX_INDEXED_TOKENS as u32) * 2;
const FX_SEED3: u64 = 0x517c_c1b7_2722_0a95;
const FX_SEED4: u64 = 0x9e37_79b9_7f4a_7c15;
const EMA_KEEP: f32 = 0.875;
const EMA_NEW: f32 = 0.125;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PldMode {
    #[default]
    Auto,
    On,
    Off,
}

impl PldMode {
    pub fn resolve_with_env(self, env_raw: Option<&str>) -> Self {
        let Some(raw) = env_raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return self;
        };
        match raw.to_ascii_lowercase().as_str() {
            MODE_AUTO => Self::Auto,
            MODE_ON => Self::On,
            MODE_OFF => Self::Off,
            _ => self,
        }
    }

    pub fn effective(self) -> Self {
        let env_val = std::env::var(PLD_ENV).ok();
        self.resolve_with_env(env_val.as_deref())
    }

    pub const fn is_enabled(self, has_drafter: bool) -> bool {
        match self {
            Self::Auto => has_drafter,
            Self::On => true,
            Self::Off => false,
        }
    }
}

impl FromStr for PldMode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            MODE_AUTO => Ok(Self::Auto),
            MODE_ON => Ok(Self::On),
            MODE_OFF => Ok(Self::Off),
            other => Err(format!(
                "GLM-5.3 option `{PLD_KEY}` takes auto, on or off, got `{other}`"
            )),
        }
    }
}

impl fmt::Display for PldMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => MODE_AUTO,
            Self::On => MODE_ON,
            Self::Off => MODE_OFF,
        })
    }
}

#[inline]
pub fn hash3(a: u32, b: u32, c: u32) -> u64 {
    let mut h = FX_SEED3;
    h = (h ^ u64::from(a)).wrapping_mul(FX_SEED4);
    h = (h ^ u64::from(b)).wrapping_mul(FX_SEED4);
    h = (h ^ u64::from(c)).wrapping_mul(FX_SEED4);
    h ^ (h >> 32)
}

#[inline]
pub fn hash4(a: u32, b: u32, c: u32, d: u32) -> u64 {
    let mut h = FX_SEED4;
    h = (h ^ u64::from(a)).wrapping_mul(FX_SEED3);
    h = (h ^ u64::from(b)).wrapping_mul(FX_SEED3);
    h = (h ^ u64::from(c)).wrapping_mul(FX_SEED3);
    h = (h ^ u64::from(d)).wrapping_mul(FX_SEED3);
    h ^ (h >> 32)
}

pub fn pack_wire_drafts(drafts: &[u32], wire_len: usize) -> Vec<u32> {
    let mut wire = vec![INVALID_DRAFT_TOKEN; wire_len];
    let copy_len = drafts.len().min(wire_len);
    wire[..copy_len].copy_from_slice(&drafts[..copy_len]);
    wire
}

pub fn unpack_wire_drafts(wire: &[u32], max_k: usize) -> Vec<u32> {
    wire.iter()
        .take(max_k.min(wire.len()))
        .copied()
        .take_while(|&tok| tok != INVALID_DRAFT_TOKEN)
        .collect()
}

#[derive(Default)]
pub struct PldIndex {
    tokens: Vec<u32>,
    prev4: Vec<u32>,
    prev3: Vec<u32>,
    head4: Vec<u32>,
    head3: Vec<u32>,
    total_pushed: u32,
}

impl PldIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn heap_bytes(&self) -> usize {
        (self.tokens.capacity()
            + self.prev4.capacity()
            + self.prev3.capacity()
            + self.head4.capacity()
            + self.head3.capacity())
            * std::mem::size_of::<u32>()
    }

    pub fn total_pushed(&self) -> u32 {
        self.total_pushed
    }

    pub fn window_len(&self) -> usize {
        (self.total_pushed as usize).min(MAX_INDEXED_TOKENS)
    }

    pub fn base_pos(&self) -> u32 {
        self.total_pushed.saturating_sub(MAX_INDEXED_TOKENS as u32)
    }

    pub fn reset(&mut self) {
        if !self.head4.is_empty() {
            self.head4.fill(EMPTY_POS);
            self.head3.fill(EMPTY_POS);
        }
        self.total_pushed = 0;
    }

    pub fn index_prompt(&mut self, prompt: &[u32]) {
        self.reset();
        self.append_tokens(prompt);
    }

    pub fn append_tokens(&mut self, incoming: &[u32]) {
        if incoming.is_empty() {
            return;
        }
        self.ensure_allocated();
        if incoming.len() >= MAX_INDEXED_TOKENS {
            let skipped = incoming.len() - MAX_INDEXED_TOKENS;
            self.head4.fill(EMPTY_POS);
            self.head3.fill(EMPTY_POS);
            if self.total_pushed.saturating_add(incoming.len() as u32) >= REBASE_LIMIT {
                self.total_pushed = 0;
            } else {
                self.total_pushed += skipped as u32;
            }
            let tail = &incoming[skipped..];
            self.append_bounded(tail, true);
            return;
        }
        if self.total_pushed.saturating_add(incoming.len() as u32) >= REBASE_LIMIT {
            let kept = self.snapshot_window();
            self.reset();
            self.append_bounded(&kept, true);
        }
        self.append_bounded(incoming, false);
    }

    #[inline]
    pub fn token_at(&self, pos: u32) -> u32 {
        self.tokens[(pos as usize) & RING_MASK]
    }

    fn ensure_allocated(&mut self) {
        if self.head4.is_empty() {
            self.tokens = vec![0; MAX_INDEXED_TOKENS];
            self.prev4 = vec![EMPTY_POS; MAX_INDEXED_TOKENS];
            self.prev3 = vec![EMPTY_POS; MAX_INDEXED_TOKENS];
            self.head4 = vec![EMPTY_POS; BUCKET_COUNT];
            self.head3 = vec![EMPTY_POS; BUCKET_COUNT];
        }
    }

    fn snapshot_window(&self) -> Vec<u32> {
        let len = self.window_len();
        let start = self.base_pos();
        (0..len as u32)
            .map(|off| self.token_at(start + off))
            .collect()
    }

    fn append_bounded(&mut self, slice: &[u32], fresh_window: bool) {
        let win_base = if fresh_window {
            self.total_pushed
        } else {
            self.base_pos()
        };
        let mut idx = 0usize;
        while idx < slice.len() && self.total_pushed - win_base < 3 {
            let pos = self.total_pushed;
            let slot = (pos as usize) & RING_MASK;
            let tok = slice[idx];
            self.tokens[slot] = tok;
            if pos - win_base >= 2 {
                let a = self.token_at(pos - 2);
                let b = self.token_at(pos - 1);
                let b3 = (hash3(a, b, tok) as usize) & BUCKET_MASK;
                self.prev3[slot] = self.head3[b3];
                self.head3[b3] = pos;
            }
            self.total_pushed = pos + 1;
            idx += 1;
        }
        if idx >= slice.len() {
            return;
        }
        let mut pos = self.total_pushed;
        let mut t0 = self.token_at(pos - 3);
        let mut t1 = self.token_at(pos - 2);
        let mut t2 = self.token_at(pos - 1);
        for &t3 in &slice[idx..] {
            let slot = (pos as usize) & RING_MASK;
            self.tokens[slot] = t3;
            let b3 = (hash3(t1, t2, t3) as usize) & BUCKET_MASK;
            self.prev3[slot] = self.head3[b3];
            self.head3[b3] = pos;
            let b4 = (hash4(t0, t1, t2, t3) as usize) & BUCKET_MASK;
            self.prev4[slot] = self.head4[b4];
            self.head4[b4] = pos;
            t0 = t1;
            t1 = t2;
            t2 = t3;
            pos += 1;
        }
        self.total_pushed = pos;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PldQuery<'a> {
    pub committed: &'a [u32],
    pub anchor: u32,
    pub max_drafts: usize,
    pub stop_tokens: &'a [u32],
    pub vocab_size: u32,
    pub pad_to_max: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PldStats {
    pub proposals: u64,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub rolling_accept_rate: f32,
    pub zero_streak: u32,
    pub low_accept_streak: u8,
    pub cooldown_remaining: u8,
    pub rearms_5gram: u64,
}

#[derive(Clone, Copy, Debug)]
struct PldProposalMeta {
    ngram_hash: u64,
    suffix3_hash: u64,
    match_pos: u32,
    drafted: u8,
}

#[derive(Clone, Copy, Debug, Default)]
struct ColdEntry {
    ngram_hash: u64,
    match_pos: u32,
}

struct EvalSpec<'a> {
    anchor: u32,
    max_drafts: usize,
    stop_tokens: &'a [u32],
    vocab_size: u32,
    pad_to_max: bool,
}

struct CandidateHit {
    match_pos: u32,
    avail: usize,
    halted_stop: Option<u32>,
}

pub struct PldState {
    index: PldIndex,
    indexed_committed: usize,
    last_committed_tok: Option<u32>,
    pending: Option<PldProposalMeta>,
    cold: [ColdEntry; COLD_CACHE_CAP],
    cold_len: usize,
    cold_cursor: usize,
    stats: PldStats,
}

impl Default for PldState {
    fn default() -> Self {
        Self {
            index: PldIndex::new(),
            indexed_committed: 0,
            last_committed_tok: None,
            pending: None,
            cold: [ColdEntry {
                ngram_hash: 0,
                match_pos: EMPTY_POS,
            }; COLD_CACHE_CAP],
            cold_len: 0,
            cold_cursor: 0,
            stats: PldStats::default(),
        }
    }
}

impl PldState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn heap_bytes(&self) -> usize {
        self.index.heap_bytes()
    }

    pub fn stats(&self) -> &PldStats {
        &self.stats
    }

    pub fn index(&self) -> &PldIndex {
        &self.index
    }

    pub fn in_cooldown(&self) -> bool {
        self.stats.cooldown_remaining > 0
    }

    pub fn cancel_pending(&mut self) {
        self.pending = None;
    }

    pub fn reset(&mut self) {
        self.index.reset();
        self.indexed_committed = 0;
        self.last_committed_tok = None;
        self.pending = None;
        self.cold_len = 0;
        self.cold_cursor = 0;
        self.stats = PldStats::default();
    }

    pub fn sync_committed(&mut self, committed: &[u32]) {
        if committed.len() < self.indexed_committed {
            self.reset();
        } else if self.indexed_committed > 0
            && self.last_committed_tok != Some(committed[self.indexed_committed - 1])
        {
            self.reset();
        }
        if committed.len() > self.indexed_committed {
            self.index
                .append_tokens(&committed[self.indexed_committed..]);
            self.indexed_committed = committed.len();
            self.last_committed_tok = committed.last().copied();
        }
    }

    pub fn record_round_outcome(&mut self, accepted: usize) {
        let Some(meta) = self.pending.take() else {
            return;
        };
        let clamped = accepted.min(usize::from(meta.drafted));
        self.stats.accepted_tokens += clamped as u64;
        let round_rate = (clamped as f32) / (f32::from(meta.drafted.max(1)));
        self.stats.rolling_accept_rate = if self.stats.proposals <= 1 {
            round_rate
        } else {
            self.stats.rolling_accept_rate * EMA_KEEP + round_rate * EMA_NEW
        };
        if clamped == 0 {
            self.stats.zero_streak += 1;
            self.mark_cold(meta.ngram_hash, meta.match_pos);
            if meta.suffix3_hash != meta.ngram_hash {
                self.mark_cold(meta.suffix3_hash, meta.match_pos);
            }
        } else {
            self.stats.zero_streak = 0;
        }
        if clamped <= LOW_ACCEPT_THRESHOLD {
            self.stats.low_accept_streak = self.stats.low_accept_streak.saturating_add(1);
            if self.stats.low_accept_streak >= LOW_ACCEPT_STREAK_TRIGGER {
                self.stats.cooldown_remaining = COOLDOWN_ROUNDS;
                self.stats.low_accept_streak = 0;
            }
        } else {
            self.stats.low_accept_streak = 0;
        }
    }

    pub fn propose(&mut self, query: PldQuery<'_>) -> Option<Vec<u32>> {
        self.sync_committed(query.committed);
        if query.max_drafts == 0
            || query.anchor >= query.vocab_size
            || query.stop_tokens.contains(&query.anchor)
        {
            self.pending = None;
            return None;
        }
        let k = query.max_drafts.min(MAX_PLD_SPEC_K);
        if self.index.window_len() < 2 {
            self.pending = None;
            return None;
        }
        let spec = EvalSpec {
            anchor: query.anchor,
            max_drafts: k,
            stop_tokens: query.stop_tokens,
            vocab_size: query.vocab_size,
            pad_to_max: query.pad_to_max,
        };
        if self.stats.cooldown_remaining > 0 {
            if let Some((meta, drafts)) = self.find_5gram(&spec) {
                self.stats.cooldown_remaining = 0;
                self.stats.low_accept_streak = 0;
                self.stats.zero_streak = 0;
                self.stats.rearms_5gram += 1;
                return Some(self.commit_proposal(meta, drafts));
            }
            self.stats.cooldown_remaining -= 1;
            self.pending = None;
            return None;
        }
        if let Some((meta, drafts)) = self.find_4gram(&spec) {
            return Some(self.commit_proposal(meta, drafts));
        }
        if let Some((meta, drafts)) = self.find_3gram(&spec) {
            return Some(self.commit_proposal(meta, drafts));
        }
        self.pending = None;
        None
    }

    fn commit_proposal(&mut self, meta: PldProposalMeta, drafts: Vec<u32>) -> Vec<u32> {
        self.stats.proposals += 1;
        self.stats.drafted_tokens += drafts.len() as u64;
        self.pending = Some(meta);
        drafts
    }

    fn is_cold(&self, ngram_hash: u64, match_pos: u32) -> bool {
        self.cold[..self.cold_len]
            .iter()
            .any(|entry| entry.match_pos == match_pos && entry.ngram_hash == ngram_hash)
    }

    fn mark_cold(&mut self, ngram_hash: u64, match_pos: u32) {
        if self.is_cold(ngram_hash, match_pos) {
            return;
        }
        self.cold[self.cold_cursor] = ColdEntry {
            ngram_hash,
            match_pos,
        };
        self.cold_cursor = (self.cold_cursor + 1) % COLD_CACHE_CAP;
        if self.cold_len < COLD_CACHE_CAP {
            self.cold_len += 1;
        }
    }

    fn find_5gram(&self, spec: &EvalSpec<'_>) -> Option<(PldProposalMeta, Vec<u32>)> {
        if self.index.window_len() < 4 {
            return None;
        }
        let end = self.index.total_pushed();
        let w = self.index.token_at(end - 4);
        let a = self.index.token_at(end - 3);
        let b = self.index.token_at(end - 2);
        let c = self.index.token_at(end - 1);
        let d = spec.anchor;
        if w == a && a == b && b == c && c == d {
            return None;
        }
        let h4 = hash4(a, b, c, d);
        let h3 = hash3(b, c, d);
        let bucket = (h4 as usize) & BUCKET_MASK;
        let min_pos = self.index.base_pos().saturating_add(4);
        let preferred = spec.max_drafts.min(PREFERRED_CONTINUATION_TOKENS);
        let mut cur = self.index.head4[bucket];
        let mut steps = 0usize;
        let mut fallback: Option<CandidateHit> = None;
        while cur != EMPTY_POS && cur >= min_pos && steps < MAX_PROBE_STEPS {
            steps += 1;
            let next = self.index.prev4[(cur as usize) & RING_MASK];
            if cur <= end.saturating_sub(2)
                && self.index.token_at(cur) == d
                && self.index.token_at(cur - 1) == c
                && self.index.token_at(cur - 2) == b
                && self.index.token_at(cur - 3) == a
                && self.index.token_at(cur - 4) == w
                && !self.is_cold(h4, cur)
                && !self.is_cold(h3, cur)
            {
                if let Some(hit) = self.eval_continuation(cur, spec) {
                    if hit.avail >= preferred {
                        return Some(self.materialize(hit, h4, h3, spec));
                    }
                    if fallback.is_none() {
                        fallback = Some(hit);
                    }
                }
            }
            cur = next;
        }
        fallback.map(|hit| self.materialize(hit, h4, h3, spec))
    }

    fn find_4gram(&self, spec: &EvalSpec<'_>) -> Option<(PldProposalMeta, Vec<u32>)> {
        if self.index.window_len() < 3 {
            return None;
        }
        let end = self.index.total_pushed();
        let a = self.index.token_at(end - 3);
        let b = self.index.token_at(end - 2);
        let c = self.index.token_at(end - 1);
        let d = spec.anchor;
        if a == b && b == c && c == d {
            return None;
        }
        let h4 = hash4(a, b, c, d);
        let h3 = hash3(b, c, d);
        let bucket = (h4 as usize) & BUCKET_MASK;
        let min_pos = self.index.base_pos().saturating_add(3);
        let preferred = spec.max_drafts.min(PREFERRED_CONTINUATION_TOKENS);
        let mut cur = self.index.head4[bucket];
        let mut steps = 0usize;
        let mut fallback: Option<CandidateHit> = None;
        while cur != EMPTY_POS && cur >= min_pos && steps < MAX_PROBE_STEPS {
            steps += 1;
            let next = self.index.prev4[(cur as usize) & RING_MASK];
            if cur <= end.saturating_sub(2)
                && self.index.token_at(cur) == d
                && self.index.token_at(cur - 1) == c
                && self.index.token_at(cur - 2) == b
                && self.index.token_at(cur - 3) == a
                && !self.is_cold(h4, cur)
                && !self.is_cold(h3, cur)
            {
                if let Some(hit) = self.eval_continuation(cur, spec) {
                    if hit.avail >= preferred {
                        return Some(self.materialize(hit, h4, h3, spec));
                    }
                    if fallback.is_none() {
                        fallback = Some(hit);
                    }
                }
            }
            cur = next;
        }
        fallback.map(|hit| self.materialize(hit, h4, h3, spec))
    }

    fn find_3gram(&self, spec: &EvalSpec<'_>) -> Option<(PldProposalMeta, Vec<u32>)> {
        let end = self.index.total_pushed();
        let b = self.index.token_at(end - 2);
        let c = self.index.token_at(end - 1);
        let d = spec.anchor;
        // Reject pure single-token runs so indentation or blank lines only fire with a 4-gram anchor.
        if b == c && c == d {
            return None;
        }
        let h3 = hash3(b, c, d);
        let bucket = (h3 as usize) & BUCKET_MASK;
        let min_pos = self.index.base_pos().saturating_add(2);
        let preferred = spec.max_drafts.min(PREFERRED_CONTINUATION_TOKENS);
        let mut cur = self.index.head3[bucket];
        let mut steps = 0usize;
        let mut fallback: Option<CandidateHit> = None;
        while cur != EMPTY_POS && cur >= min_pos && steps < MAX_PROBE_STEPS {
            steps += 1;
            let next = self.index.prev3[(cur as usize) & RING_MASK];
            if cur <= end.saturating_sub(2)
                && self.index.token_at(cur) == d
                && self.index.token_at(cur - 1) == c
                && self.index.token_at(cur - 2) == b
                && !self.is_cold(h3, cur)
            {
                if let Some(hit) = self.eval_continuation(cur, spec) {
                    if hit.avail >= preferred {
                        return Some(self.materialize(hit, h3, h3, spec));
                    }
                    if fallback.is_none() {
                        fallback = Some(hit);
                    }
                }
            }
            cur = next;
        }
        fallback.map(|hit| self.materialize(hit, h3, h3, spec))
    }

    fn eval_continuation(&self, match_pos: u32, spec: &EvalSpec<'_>) -> Option<CandidateHit> {
        let end = self.index.total_pushed();
        let scan_limit = spec.max_drafts.max(PREFERRED_CONTINUATION_TOKENS);
        let mut avail = 0usize;
        let mut halted_stop = None;
        for step in 0..scan_limit {
            let p = match_pos + 1 + step as u32;
            if p > end {
                break;
            }
            let tok = if p < end {
                self.index.token_at(p)
            } else {
                spec.anchor
            };
            if tok >= spec.vocab_size {
                break;
            }
            if spec.stop_tokens.contains(&tok) {
                halted_stop = Some(tok);
                break;
            }
            avail += 1;
        }
        if avail < MIN_CONTINUATION_TOKENS {
            return None;
        }
        Some(CandidateHit {
            match_pos,
            avail,
            halted_stop,
        })
    }

    fn materialize(
        &self,
        hit: CandidateHit,
        ngram_hash: u64,
        suffix3_hash: u64,
        spec: &EvalSpec<'_>,
    ) -> (PldProposalMeta, Vec<u32>) {
        let end = self.index.total_pushed();
        let copy_n = hit.avail.min(spec.max_drafts);
        let target_len = if spec.pad_to_max {
            spec.max_drafts
        } else {
            copy_n
        };
        let mut out = Vec::with_capacity(target_len);
        for step in 0..copy_n {
            let p = hit.match_pos + 1 + step as u32;
            let tok = if p < end {
                self.index.token_at(p)
            } else {
                spec.anchor
            };
            out.push(tok);
        }
        if out.len() < target_len {
            if let Some(stop_tok) = hit.halted_stop.filter(|&t| t < spec.vocab_size) {
                out.resize(target_len, stop_tok);
            } else if hit.match_pos + (hit.avail as u32) == end {
                // Periodic tail hit end of history: wrap over the valid continuation cycle.
                while out.len() < target_len {
                    let wrapped = out[out.len() % copy_n];
                    out.push(wrapped);
                }
            } else {
                let pad_tok = *out.last().expect("continuation has >= 2 tokens");
                out.resize(target_len, pad_tok);
            }
        }
        let meta = PldProposalMeta {
            ngram_hash,
            suffix3_hash,
            match_pos: hit.match_pos,
            drafted: out.len() as u8,
        };
        (meta, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::glm5_next::{
        drafter::{
            host_tests::{ring_layer0_max_abs_diff, synthetic_cpu_drafter},
            HeadCandidates, CANDIDATES, DRAFTS, HIDDEN, TAP_LAYERS, TAP_WIDTH,
        },
        spec::accept_prefix,
    };
    use candle_core::{DType, Device, Tensor};

    const TEST_STOP: u32 = 999;
    const LARGE_VOCAB: u32 = 154_880;

    fn query<'a>(
        committed: &'a [u32],
        anchor: u32,
        max_drafts: usize,
        stop_tokens: &'a [u32],
    ) -> PldQuery<'a> {
        PldQuery {
            committed,
            anchor,
            max_drafts,
            stop_tokens,
            vocab_size: LARGE_VOCAB,
            pad_to_max: true,
        }
    }

    #[test]
    fn pld_mode_cli_and_env_override_resolution() {
        assert_eq!(PldMode::default(), PldMode::Auto);
        assert_eq!("auto".parse::<PldMode>(), Ok(PldMode::Auto));
        assert_eq!("on".parse::<PldMode>(), Ok(PldMode::On));
        assert_eq!("off".parse::<PldMode>(), Ok(PldMode::Off));
        assert_eq!(PldMode::Auto.to_string(), "auto");
        assert_eq!(PldMode::On.to_string(), "on");
        assert_eq!(PldMode::Off.to_string(), "off");
        assert!("invalid".parse::<PldMode>().is_err());

        assert!(PldMode::Auto.is_enabled(true));
        assert!(!PldMode::Auto.is_enabled(false));
        assert!(PldMode::On.is_enabled(true));
        assert!(PldMode::On.is_enabled(false));
        assert!(!PldMode::Off.is_enabled(true));
        assert!(!PldMode::Off.is_enabled(false));

        assert_eq!(PldMode::Auto.resolve_with_env(Some("on")), PldMode::On);
        assert_eq!(PldMode::On.resolve_with_env(Some(" OFF ")), PldMode::Off);
        assert_eq!(PldMode::Off.resolve_with_env(Some("Auto")), PldMode::Auto);
        assert_eq!(PldMode::Auto.resolve_with_env(Some("")), PldMode::Auto);
        assert_eq!(PldMode::On.resolve_with_env(Some("bogus")), PldMode::On);
    }

    #[test]
    fn rolling_131k_index_incremental_append_recency_and_memory_budget() {
        let mut pld = PldState::new();
        assert_eq!(pld.heap_bytes(), 0);

        // Build a 150K prompt (> MAX_INDEXED_TOKENS = 131_072) to exercise rolling window eviction.
        let total_prompt = 150_000usize;
        let mut history: Vec<u32> = (0..total_prompt as u32)
            .map(|i| 100 + ((i.wrapping_mul(2654435761)) % 50_000))
            .collect();

        // Place an evicted occurrence before the 131K tail window (index 1000).
        let stale_evicted_sig = [70_001u32, 70_002, 70_003, 70_004];
        history[1_000..1_004].copy_from_slice(&stale_evicted_sig);
        history[1_004..1_011]
            .copy_from_slice(&[90_001, 90_002, 90_003, 90_004, 90_005, 90_006, 90_007]);

        // Place an older in-window occurrence at index 40_000 (inside the last 131_072 tokens).
        let edit_sig = [80_010u32, 80_020, 80_030, 80_040];
        let old_cont = [11_001u32, 11_002, 11_003, 11_004, 11_005, 11_006, 11_007];
        history[40_000..40_004].copy_from_slice(&edit_sig);
        history[40_004..40_011].copy_from_slice(&old_cont);

        // Place a newer occurrence at index 140_000 that edits the function body.
        let new_cont = [22_001u32, 22_002, 22_003, 22_004, 22_005, 22_006, 22_007];
        history[140_000..140_004].copy_from_slice(&edit_sig);
        history[140_004..140_011].copy_from_slice(&new_cont);

        // Append query prefix [80_010, 80_020, 80_030] at the end of committed, with anchor 80_040.
        history.extend_from_slice(&edit_sig[..3]);
        let drafted = pld
            .propose(query(&history, edit_sig[3], 7, &[TEST_STOP]))
            .expect("in-window 4-gram must hit");
        // Most-recent edit at 140_000 must win over stale occurrence at 40_000.
        assert_eq!(drafted, new_cont);
        assert!(
            pld.heap_bytes() <= MAX_PLD_STATE_BYTES,
            "PLD heap bytes {} exceeded 2.5 MiB cap {}",
            pld.heap_bytes(),
            MAX_PLD_STATE_BYTES
        );
        pld.record_round_outcome(7);

        // Evicted signature from index 1_000 is outside the 131_072 rolling window and must not fire.
        history.push(edit_sig[3]);
        history.extend_from_slice(&new_cont);
        history.extend_from_slice(&stale_evicted_sig[..3]);
        assert_eq!(
            pld.propose(query(&history, stale_evicted_sig[3], 7, &[TEST_STOP])),
            None
        );

        // O(1) incremental decode append of a brand-new 15-token span, then draft up to spec_k = 15.
        history.push(stale_evicted_sig[3]);
        let fresh_hdr = [81_100u32, 81_200, 81_300, 81_400];
        let fresh_15: Vec<u32> = (0..15).map(|i| 33_000 + i).collect();
        history.extend_from_slice(&fresh_hdr);
        history.extend_from_slice(&fresh_15);
        history.extend_from_slice(&fresh_hdr[..3]);
        let got_15 = pld
            .propose(query(&history, fresh_hdr[3], MAX_PLD_SPEC_K, &[TEST_STOP]))
            .expect("incremental 15-token continuation must hit");
        assert_eq!(got_15, fresh_15);

        // State reuse recycles buffers in place with zero memory growth and zero stale hits.
        let cap_before = pld.heap_bytes();
        pld.reset();
        assert_eq!(pld.heap_bytes(), cap_before);
        let short = vec![10, 20, 30, 81_100, 81_200, 81_300];
        assert_eq!(pld.propose(query(&short, 81_400, 7, &[TEST_STOP])), None);
    }

    #[test]
    fn trivial_ngram_guard_continuation_quality_cooldown_and_5gram_rearm() {
        let mut pld = PldState::new();

        // 1. Trivial [t, t, t] 3-gram must be rejected unless anchored by a distinct 4-gram context.
        let indent_prompt = vec![
            50, 7, 7, 7, 60, 61, 62, 63, 64, // [50, 7, 7, 7] -> [60..64]
            99, 7,
            7, // tail + anchor=7 forms 4-gram [99, 7, 7, 7] (miss) and 3-gram [7, 7, 7]
        ];
        assert_eq!(
            pld.propose(query(&indent_prompt, 7, 4, &[TEST_STOP])),
            None,
            "pure [7, 7, 7] 3-gram without matching 4-gram context must not misfire"
        );

        // When anchored by distinct 4-gram [50, 7, 7, 7], it IS allowed and hits.
        let mut anchored = indent_prompt.clone();
        anchored.extend_from_slice(&[7, 50, 7, 7]);
        assert_eq!(
            pld.propose(query(&anchored, 7, 4, &[TEST_STOP])),
            Some(vec![60, 61, 62, 63])
        );
        pld.record_round_outcome(4);

        // Pure 4-identical [7, 7, 7, 7] has no distinct context and must also be rejected.
        let all_same = vec![7, 7, 7, 7, 80, 81, 82, 83, 7, 7, 7];
        pld.reset();
        assert_eq!(pld.propose(query(&all_same, 7, 4, &[TEST_STOP])), None);

        // 2. Continuation quality: prefers >= 3 tokens before EOS over a 2-token match, rejects < 2.
        pld.reset();
        let qual_hist = vec![
            // Older occurrence has 5 valid tokens before EOS:
            1, 2, 3, 4, 101, 102, 103, 104, 105, TEST_STOP,
            // Most-recent occurrence has only 2 valid tokens before EOS:
            1, 2, 3, 4, 201, 202, TEST_STOP, // Query tail:
            1, 2, 3,
        ];
        let picked = pld
            .propose(query(&qual_hist, 4, 5, &[TEST_STOP]))
            .expect("should prefer >= 3 continuation match");
        assert_eq!(picked, vec![101, 102, 103, 104, 105]);
        pld.record_round_outcome(5);

        // Continuation of only 1 token before EOS falls through (returns None).
        pld.reset();
        let too_short = vec![9, 8, 7, 6, 555, TEST_STOP, 9, 8, 7];
        assert_eq!(pld.propose(query(&too_short, 6, 4, &[TEST_STOP])), None);

        // Continuation of 2 tokens before EOS (with no longer alternative) pads cleanly with EOS.
        let two_before_eos = vec![9, 8, 7, 6, 555, 556, TEST_STOP, 9, 8, 7];
        assert_eq!(
            pld.propose(query(&two_before_eos, 6, 4, &[TEST_STOP])),
            Some(vec![555, 556, TEST_STOP, TEST_STOP])
        );

        // Multimodal salted tokens (>= vocab_size) are never emitted as drafts.
        pld.reset();
        let salted = 0x8000_0012u32;
        let mm_hist = vec![11, 12, 13, 14, 401, salted, 402, 403, 11, 12, 13];
        assert_eq!(pld.propose(query(&mm_hist, 14, 4, &[TEST_STOP])), None);

        // 3. Cold-position marking on 0 accepted + Cooldown after 2 consecutive <= 1 rounds + 5-gram re-arm.
        pld.reset();
        let mut seq = vec![
            // Occurrence A (older, good continuation):
            300, 301, 302, 303, 410, 411, 412, 413,
            // Occurrence B (newer, will fail with 0 accepted):
            300, 301, 302, 303, 910, 911, 912, 913,
            // Distinct 5-gram pattern for instant re-arm later:
            500, 501, 502, 503, 504, 610, 611, 612, 613,
            // Trigger #1 for [300, 301, 302, 303]:
            300, 301, 302,
        ];
        let prop1 = pld
            .propose(query(&seq, 303, 4, &[TEST_STOP]))
            .expect("hits newer occurrence B");
        assert_eq!(prop1, vec![910, 911, 912, 913]);
        // Round 1 accepts 0 drafts -> marks Occurrence B cold (both 4-gram and suffix 3-gram), streak = 1.
        pld.record_round_outcome(0);
        assert_eq!(pld.stats().zero_streak, 1);
        assert!(!pld.in_cooldown());

        // Querying [300, 301, 302, 303] again must skip cold Occurrence B and pick Occurrence A!
        seq.extend_from_slice(&[303, 888, TEST_STOP, 300, 301, 302]);
        let prop2 = pld
            .propose(query(&seq, 303, 4, &[TEST_STOP]))
            .expect("skips cold B and hits older A");
        assert_eq!(prop2, vec![410, 411, 412, 413]);
        // Suppose Round 2 accepts only 1 draft -> 2nd consecutive <= 1 round triggers COOLDOWN_ROUNDS = 8!
        pld.record_round_outcome(1);
        assert!(pld.in_cooldown());
        assert_eq!(pld.stats().cooldown_remaining, COOLDOWN_ROUNDS);

        // During cooldown, ordinary 3-gram / 4-gram matches are suppressed so DFlash2 runs directly.
        for (idx, expected_rem) in (5..COOLDOWN_ROUNDS).rev().enumerate() {
            seq.extend_from_slice(&[303, 950 + idx as u32, 300, 301, 302]);
            assert_eq!(pld.propose(query(&seq, 303, 4, &[TEST_STOP])), None);
            assert_eq!(pld.stats().cooldown_remaining, expected_rem);
        }

        // Mid-cooldown: a fresh exact 5-gram [500, 501, 502, 503, 504] instantly re-arms PLD!
        seq.extend_from_slice(&[303, 500, 501, 502, 503]);
        let rearmed = pld
            .propose(query(&seq, 504, 4, &[TEST_STOP]))
            .expect("fresh 5-gram must instantly re-arm PLD");
        assert_eq!(rearmed, vec![610, 611, 612, 613]);
        assert!(!pld.in_cooldown());
        assert_eq!(pld.stats().rearms_5gram, 1);
        pld.record_round_outcome(4);

        // Verify full 8-round cooldown expiry when no 5-gram appears.
        seq.extend_from_slice(&[504, 300, 301, 302]);
        assert!(pld.propose(query(&seq, 303, 4, &[TEST_STOP])).is_some());
        pld.record_round_outcome(0);
        seq.extend_from_slice(&[303, 500, 501, 502, 503]);
        assert!(pld.propose(query(&seq, 504, 4, &[TEST_STOP])).is_some());
        pld.record_round_outcome(1);
        assert_eq!(pld.stats().cooldown_remaining, COOLDOWN_ROUNDS);
        for step in 0..COOLDOWN_ROUNDS {
            seq.push(700 + u32::from(step));
            assert_eq!(
                pld.propose(query(&seq, 750 + u32::from(step), 4, &[TEST_STOP])),
                None
            );
        }
        assert!(!pld.in_cooldown());
        // On round 9 after cooldown, 4-gram probing is active again.
        let probe_again = [810u32, 811, 812, 813];
        seq.extend_from_slice(&probe_again);
        seq.extend_from_slice(&[820, 821, 822, 823]);
        seq.extend_from_slice(&probe_again[..3]);
        assert_eq!(
            pld.propose(query(&seq, probe_again[3], 4, &[TEST_STOP])),
            Some(vec![820, 821, 822, 823])
        );
    }

    // Deterministic position-and-prefix-dependent tap generator representing target model hidden taps.
    fn target_tap_row(
        tokens_prefix: &[u32],
        pos: usize,
        dev: &Device,
    ) -> candle_core::Result<Tensor> {
        let tok = tokens_prefix[pos];
        let prev = if pos > 0 { tokens_prefix[pos - 1] } else { 0 };
        let mut row = Vec::with_capacity(TAP_WIDTH);
        let mut s = u64::from(tok)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add((pos as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
            ^ u64::from(prev);
        for _ in 0..TAP_WIDTH {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = (((s >> 33) as i32 % 1000) as f32) * 0.0005;
            row.push(v);
        }
        Tensor::from_vec(row, (1, TAP_WIDTH), dev)?.to_dtype(DType::F16)
    }

    fn split_tap_layers(packed_rows: &Tensor) -> candle_core::Result<[Tensor; TAP_LAYERS.len()]> {
        let rows = packed_rows.dim(0)?;
        let mut out: Vec<Tensor> = Vec::with_capacity(TAP_LAYERS.len());
        for idx in 0..TAP_LAYERS.len() {
            out.push(
                packed_rows
                    .narrow(1, idx * HIDDEN, HIDDEN)?
                    .reshape((rows, HIDDEN))?
                    .contiguous()?,
            );
        }
        Ok(out.try_into().expect("5 tap layers"))
    }

    fn embed_for_token(tok: u32, dev: &Device) -> candle_core::Result<Tensor> {
        let mut vals = Vec::with_capacity(HIDDEN);
        let mut s = u64::from(tok).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x94d0_49bb_1331_11eb;
        for _ in 0..HIDDEN {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            vals.push((((s >> 33) as i32 % 1000) as f32) * 0.001);
        }
        Tensor::from_vec(vals, (1, HIDDEN), dev)?.to_dtype(DType::F16)
    }

    fn synthetic_head_cands(hidden: &Tensor, vocab: usize) -> candle_core::Result<HeadCandidates> {
        let rows = hidden.dim(0)?;
        let h_f32 = hidden.to_dtype(DType::F32)?;
        let flat = h_f32.narrow(1, 0, CANDIDATES)?.to_vec2::<f32>()?;
        let mut vals = Vec::with_capacity(rows * CANDIDATES);
        let mut ids = Vec::with_capacity(rows * CANDIDATES);
        for (r, row_vals) in flat.iter().enumerate() {
            for (c, &v) in row_vals.iter().enumerate() {
                vals.push(4.0 - (c as f32) * 0.1 + v * 0.05);
                ids.push(((r * 13 + c * 7 + 3) % (vocab - 2) + 1) as u32);
            }
        }
        let dev = hidden.device();
        Ok(HeadCandidates {
            vals: Tensor::from_vec(vals, (rows, CANDIDATES), dev)?,
            ids: Tensor::from_vec(ids, (rows, CANDIDATES), dev)?,
        })
    }

    // Deterministic target model whose greedy next token depends on the exact prefix so any wrong draft diverges.
    fn build_scripted_session(vocab: u32) -> (Vec<u32>, Vec<u32>) {
        let v = vocab - 4;
        let span_code: Vec<u32> = (10..28).map(|x| x % v + 1).collect();
        let span_json: Vec<u32> = (40..58).map(|x| x % v + 1).collect();
        let span_5gram_rearm: Vec<u32> = (70..86).map(|x| x % v + 1).collect();

        let mut prompt = vec![2, 5, 8];
        prompt.extend_from_slice(&span_code);
        prompt.extend_from_slice(&[3, 6, 9]);
        prompt.extend_from_slice(&span_json);
        prompt.extend_from_slice(&[4, 7, 11]);
        prompt.extend_from_slice(&span_5gram_rearm);
        prompt.extend_from_slice(&span_code[..3]);

        let mut target_gen = Vec::new();
        target_gen.extend_from_slice(&span_code[3..]);
        target_gen.extend_from_slice(
            &[111, 112, 113, 114, 115, 116, 117, 118, 119, 120].map(|x| x % v + 1),
        );
        target_gen.extend_from_slice(&span_json[..4]);
        target_gen.push((span_json[4] + 17) % v + 1);
        target_gen.extend_from_slice(&span_code[..4]);
        target_gen.push((span_code[4] + 19) % v + 1);
        target_gen.extend_from_slice(&[131, 132, 133, 134].map(|x| x % v + 1));
        target_gen.extend_from_slice(&span_5gram_rearm);
        target_gen.extend_from_slice(&[141, 142, 143, 144, 145].map(|x| x % v + 1));
        target_gen.extend_from_slice(&span_json);
        (prompt, target_gen)
    }

    fn greedy_oracle_row(truth_full: &[u32], cur_prefix: &[u32], vocab: u32) -> u32 {
        let pos = cur_prefix.len();
        if pos < truth_full.len() && cur_prefix == &truth_full[..pos] {
            truth_full[pos]
        } else {
            let last = *cur_prefix.last().unwrap_or(&1);
            (last.wrapping_mul(31).wrapping_add(pos as u32) % (vocab - 4)) + 1
        }
    }

    #[test]
    fn hybrid_pld_dflash2_cpu_e2e_matches_greedy_and_keeps_drafter_kv_zero_drift(
    ) -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let (drafter, vocab_usize) = synthetic_cpu_drafter(&dev)?;
        let vocab = vocab_usize as u32;
        let stop_id = vocab - 1;
        let mask_embed = Tensor::zeros((1, HIDDEN), DType::F32, &dev)?.affine(1.0, 1e-4)?;

        let (prompt, expected_gen) = build_scripted_session(vocab);
        let mut truth_full = prompt.clone();
        truth_full.extend_from_slice(&expected_gen);
        truth_full.push(stop_id);

        // 1. Single-token greedy target decoding baseline.
        let mut greedy_tokens = prompt.clone();
        while greedy_tokens.len() - prompt.len() < expected_gen.len() {
            let next = greedy_oracle_row(&truth_full, &greedy_tokens, vocab);
            greedy_tokens.push(next);
        }
        assert_eq!(&greedy_tokens[prompt.len()..], expected_gen.as_slice());

        // 2. Pure DFlash2 reference state (ingests every prompt + accepted tap via propose_round_with).
        let mut pure_dflash_state = drafter.new_state()?;
        let mut prompt_tap_rows = Vec::with_capacity(prompt.len());
        for pos in 0..prompt.len() {
            prompt_tap_rows.push(target_tap_row(&prompt, pos, &dev)?);
        }
        let prompt_taps = Tensor::cat(&prompt_tap_rows, 0)?;
        drafter.append_context(&mut pure_dflash_state, &prompt_taps, 0)?;

        // 3. Hybrid PLD + DFlash2 speculative engine run.
        let mut hybrid_dflash_state = drafter.new_state()?;
        drafter.append_context(&mut hybrid_dflash_state, &prompt_taps, 0)?;

        let mut pld = PldState::new();
        let mut committed = prompt.clone();
        let first_tok = greedy_oracle_row(&truth_full, &committed, vocab);
        let mut emitted_all = vec![first_tok];
        let spec_k = DRAFTS;

        let mut pld_round_count = 0usize;
        let mut dflash_round_count = 0usize;
        let mut dflash_after_pld_checks = 0usize;
        let mut prev_was_pld;

        // Initial post-prefill draft proposal (tap = None, drafter_state already at prompt.len()).
        let mut drafts = if let Some(d) = pld.propose(PldQuery {
            committed: &committed,
            anchor: first_tok,
            max_drafts: spec_k,
            stop_tokens: &[stop_id],
            vocab_size: vocab,
            pad_to_max: true,
        }) {
            prev_was_pld = true;
            pld_round_count += 1;
            d
        } else {
            prev_was_pld = false;
            dflash_round_count += 1;
            let anchor_emb = embed_for_token(first_tok, &dev)?;
            let hidden = drafter.block_hidden(
                &mut hybrid_dflash_state,
                &anchor_emb,
                &mask_embed,
                committed.len() - 1,
            )?;
            let cands = synthetic_head_cands(
                &hidden
                    .narrow(0, 1, spec_k)?
                    .to_dtype(DType::F16)?
                    .contiguous()?,
                vocab_usize,
            )?;
            drafter.select_n(&hidden, &cands, first_tok, spec_k)?
        };

        while emitted_all.len() < expected_gen.len() {
            let p = committed.len();
            let t_last = *emitted_all.last().unwrap();
            let rem = expected_gen.len() - emitted_all.len();
            let k_eff = drafts.len().min(spec_k).min(rem);
            let mut verify_ids = Vec::with_capacity(1 + k_eff);
            verify_ids.push(t_last);
            verify_ids.extend_from_slice(&drafts[..k_eff]);

            // Target forward_verify produces greedy argmax + hidden taps for [t_last, d_1..d_{k_eff}].
            let mut scratch = committed.clone();
            let mut verify_argmax = Vec::with_capacity(verify_ids.len());
            let mut verify_tap_rows = Vec::with_capacity(verify_ids.len());
            for (idx, &tok) in verify_ids.iter().enumerate() {
                scratch.push(tok);
                verify_tap_rows.push(target_tap_row(&scratch, p + idx, &dev)?);
                verify_argmax.push(greedy_oracle_row(&truth_full, &scratch, vocab));
            }
            let verify_taps_packed = Tensor::cat(&verify_tap_rows, 0)?;
            let verify_tap_arr = split_tap_layers(&verify_taps_packed)?;
            let tap_refs: [&Tensor; TAP_LAYERS.len()] = std::array::from_fn(|i| &verify_tap_arr[i]);

            let raw_m = accept_prefix(&verify_ids[1..], &verify_argmax);
            let m = raw_m.min(rem.saturating_sub(1));
            let accepted_rows = 1 + m;

            pld.record_round_outcome(raw_m);

            for &tok in &verify_argmax[..=m] {
                if emitted_all.len() < expected_gen.len() {
                    emitted_all.push(tok);
                }
            }
            committed.extend_from_slice(&verify_ids[..accepted_rows]);

            // Advance pure-DFlash2 reference context with the exact same committed rows p..p+accepted_rows.
            let accepted_taps = verify_taps_packed
                .narrow(0, 0, accepted_rows)?
                .contiguous()?;
            drafter.append_context(&mut pure_dflash_state, &accepted_taps, p)?;

            if emitted_all.len() >= expected_gen.len() {
                // Sync final accepted taps on hybrid too and verify zero KV drift at end of run.
                drafter.append_context(&mut hybrid_dflash_state, &accepted_taps, p)?;
                break;
            }

            let bonus = *emitted_all.last().unwrap();
            if let Some(next_pld) = pld.propose(PldQuery {
                committed: &committed,
                anchor: bonus,
                max_drafts: spec_k,
                stop_tokens: &[stop_id],
                vocab_size: vocab,
                pad_to_max: true,
            }) {
                // PLD hit: skip 5-layer DFlash2 block/head/selector, feed accepted taps into context ring!
                drafter.append_context(&mut hybrid_dflash_state, &accepted_taps, p)?;
                assert_eq!(hybrid_dflash_state.next_pos(), p + accepted_rows);
                assert_eq!(hybrid_dflash_state.next_pos(), pure_dflash_state.next_pos());
                prev_was_pld = true;
                pld_round_count += 1;
                drafts = next_pld;
            } else {
                // PLD miss or cooldown: DFlash2 runs propose_round_with immediately!
                let anchor_emb = embed_for_token(bonus, &dev)?;
                let dflash_drafts = drafter.propose_round_with(
                    &mut hybrid_dflash_state,
                    &tap_refs,
                    0,
                    accepted_rows,
                    p,
                    bonus,
                    &anchor_emb,
                    &mask_embed,
                    spec_k,
                    |h| synthetic_head_cands(h, vocab_usize),
                )?;

                // Verify pure_dflash_state produces the EXACT SAME drafts and zero KV ring drift!
                let ref_hidden = drafter.block_hidden(
                    &mut pure_dflash_state,
                    &anchor_emb,
                    &mask_embed,
                    p + m,
                )?;
                let ref_cands = synthetic_head_cands(
                    &ref_hidden
                        .narrow(0, 1, spec_k)?
                        .to_dtype(DType::F16)?
                        .contiguous()?,
                    vocab_usize,
                )?;
                let ref_drafts = drafter.select_n(&ref_hidden, &ref_cands, bonus, spec_k)?;

                assert_eq!(hybrid_dflash_state.next_pos(), pure_dflash_state.next_pos());
                assert_eq!(hybrid_dflash_state.filled(), pure_dflash_state.filled());
                let kv_diff = ring_layer0_max_abs_diff(
                    &hybrid_dflash_state,
                    &pure_dflash_state,
                    hybrid_dflash_state.next_pos(),
                )?;
                assert!(
                    kv_diff <= 1e-6,
                    "DFlash2 KV ring drifted by {kv_diff} after PLD rounds"
                );
                assert_eq!(
                    dflash_drafts, ref_drafts,
                    "DFlash2 drafts after PLD round diverged from pure-DFlash2 baseline"
                );
                if prev_was_pld {
                    dflash_after_pld_checks += 1;
                }
                prev_was_pld = false;
                dflash_round_count += 1;
                drafts = dflash_drafts;
            }
        }

        // Verify exact token identity against greedy target decoding and exercises of both engines!
        assert_eq!(emitted_all, expected_gen);
        assert!(
            pld_round_count >= 4,
            "expected multiple PLD rounds, got {pld_round_count}"
        );
        assert!(
            dflash_round_count >= 4,
            "expected multiple DFlash2 rounds, got {dflash_round_count}"
        );
        assert!(
            dflash_after_pld_checks >= 2,
            "expected >= 2 PLD -> DFlash2 handoffs verified, got {dflash_after_pld_checks}"
        );
        assert!(
            pld.stats().rearms_5gram >= 1,
            "expected mid-cooldown 5-gram instant re-arm in e2e run"
        );
        let final_kv_diff = ring_layer0_max_abs_diff(
            &hybrid_dflash_state,
            &pure_dflash_state,
            hybrid_dflash_state.next_pos(),
        )?;
        assert!(final_kv_diff <= 1e-6, "final KV diff {final_kv_diff}");

        // 4. Standalone PLD simulation (no DFlash2 drafter loaded: empty drafts on miss -> 1-tok step).
        let mut standalone_pld = PldState::new();
        let mut st_committed = prompt.clone();
        let st_first = greedy_oracle_row(&truth_full, &st_committed, vocab);
        let mut st_emitted = vec![st_first];
        let mut st_drafts = standalone_pld
            .propose(PldQuery {
                committed: &st_committed,
                anchor: st_first,
                max_drafts: DEFAULT_PLD_SPEC_K,
                stop_tokens: &[stop_id],
                vocab_size: vocab,
                pad_to_max: true,
            })
            .unwrap_or_default();
        while st_emitted.len() < expected_gen.len() {
            let t_last = *st_emitted.last().unwrap();
            let rem = expected_gen.len() - st_emitted.len();
            let k_eff = st_drafts.len().min(DEFAULT_PLD_SPEC_K).min(rem);
            if k_eff == 0 {
                st_committed.push(t_last);
                let next_tok = greedy_oracle_row(&truth_full, &st_committed, vocab);
                st_emitted.push(next_tok);
                st_drafts = standalone_pld
                    .propose(PldQuery {
                        committed: &st_committed,
                        anchor: next_tok,
                        max_drafts: DEFAULT_PLD_SPEC_K,
                        stop_tokens: &[stop_id],
                        vocab_size: vocab,
                        pad_to_max: true,
                    })
                    .unwrap_or_default();
            } else {
                let mut verify_ids = vec![t_last];
                verify_ids.extend_from_slice(&st_drafts[..k_eff]);
                let mut scratch = st_committed.clone();
                let mut argmax = Vec::with_capacity(verify_ids.len());
                for &tok in &verify_ids {
                    scratch.push(tok);
                    argmax.push(greedy_oracle_row(&truth_full, &scratch, vocab));
                }
                let raw_m = accept_prefix(&verify_ids[1..], &argmax);
                let m = raw_m.min(rem.saturating_sub(1));
                standalone_pld.record_round_outcome(raw_m);
                for &tok in &argmax[..=m] {
                    if st_emitted.len() < expected_gen.len() {
                        st_emitted.push(tok);
                    }
                }
                st_committed.extend_from_slice(&verify_ids[..1 + m]);
                let bonus = *st_emitted.last().unwrap();
                st_drafts = standalone_pld
                    .propose(PldQuery {
                        committed: &st_committed,
                        anchor: bonus,
                        max_drafts: DEFAULT_PLD_SPEC_K,
                        stop_tokens: &[stop_id],
                        vocab_size: vocab,
                        pad_to_max: true,
                    })
                    .unwrap_or_default();
            }
        }
        assert_eq!(st_emitted, expected_gen);
        Ok(())
    }

    #[test]
    fn wire_draft_packing_preserves_empty_and_partial_lengths() {
        assert_eq!(
            unpack_wire_drafts(&pack_wire_drafts(&[], 7), 7),
            Vec::<u32>::new()
        );
        assert_eq!(
            unpack_wire_drafts(&pack_wire_drafts(&[0, 12, 0], 7), 7),
            vec![0, 12, 0]
        );
        assert_eq!(
            unpack_wire_drafts(&pack_wire_drafts(&[1, 2, 3, 4, 5], 7), 3),
            vec![1, 2, 3]
        );
    }
}
