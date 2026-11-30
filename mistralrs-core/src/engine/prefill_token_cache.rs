use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{Arc, LazyLock, Mutex, OnceLock, Weak},
};
use tokenizers::Tokenizer;

pub(crate) const MIN_CACHE_PROMPT_BYTES: usize = 2048;
pub(crate) const MAX_ENTRIES: usize = 128;
pub(crate) const MAX_TOTAL_TOKENS: usize = 16 * 1024 * 1024;
pub(crate) const TOKEN_PREFIX_CACHE_ENV: &str = "MISTRALRS_TOKEN_PREFIX_CACHE";

const FINGERPRINT_WINDOW_BYTES: usize = 32;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
const PROBE_TEXT_A: &str = "Hello, world! 12345";
const PROBE_TEXT_B: &str = "foo bar\nbaz";
const PROBE_TEXT_C: &str = " trailing_check?!";
const PROBE_SPACED_B: &str = " assistant\n response";
const MAX_SELF_CHECK_DELIMS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitSide {
    After,
    Before,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SuffixCombine {
    Direct,
    ReappendTrailing(Box<[u32]>),
}

impl SuffixCombine {
    fn combine(&self, prefix_tokens: &[u32], suffix_tokens: &[u32]) -> Option<Vec<u32>> {
        match self {
            Self::Direct => {
                let mut out = Vec::with_capacity(prefix_tokens.len() + suffix_tokens.len());
                out.extend_from_slice(prefix_tokens);
                out.extend_from_slice(suffix_tokens);
                Some(out)
            }
            Self::ReappendTrailing(trailing) => {
                let core_len = prefix_tokens.len().checked_sub(trailing.len())?;
                if &prefix_tokens[core_len..] != trailing.as_ref() {
                    return None;
                }
                let mut out = Vec::with_capacity(prefix_tokens.len() + suffix_tokens.len());
                out.extend_from_slice(&prefix_tokens[..core_len]);
                out.extend_from_slice(suffix_tokens);
                out.extend_from_slice(trailing);
                Some(out)
            }
        }
    }
}

#[derive(Debug)]
struct BoundarySpec {
    all_added: Vec<String>,
    safe_delims: Vec<String>,
    safe_set: HashSet<String>,
    max_added_len: usize,
    first_byte_mask: [bool; 256],
    safe_first_byte_mask: [bool; 256],
    side: SplitSide,
    combine: SuffixCombine,
}

impl BoundarySpec {
    fn straddles_any_added(&self, bytes: &[u8], pos: usize) -> bool {
        if pos == 0 || pos >= bytes.len() || self.max_added_len <= 1 {
            return false;
        }
        let start_min = pos.saturating_sub(self.max_added_len - 1);
        for s in start_min..pos {
            if !self.first_byte_mask[usize::from(bytes[s])] {
                continue;
            }
            let min_needed = pos - s + 1;
            for tok in &self.all_added {
                let tlen = tok.len();
                if tlen < min_needed {
                    break;
                }
                if s + tlen <= bytes.len() && &bytes[s..s + tlen] == tok.as_bytes() {
                    return true;
                }
            }
        }
        false
    }

    fn find_clean_anchor(&self, bytes: &[u8], mut pos: usize) -> usize {
        while pos > 0 && self.straddles_any_added(bytes, pos) {
            pos -= 1;
        }
        pos
    }

    // Replays forward leftmost-longest AddedToken matching from a straddle-free anchor.
    fn verify_match_in_window(&self, text: &str, match_start: usize, match_end: usize) -> bool {
        let bytes = text.as_bytes();
        if match_start >= match_end || match_end > bytes.len() {
            return false;
        }
        let mut cursor = self.find_clean_anchor(bytes, match_start);
        while cursor <= match_start {
            if self.first_byte_mask[usize::from(bytes[cursor])] {
                if let Some(tok) = self.all_added.iter().find(|tok| {
                    let tlen = tok.len();
                    cursor + tlen <= bytes.len() && &bytes[cursor..cursor + tlen] == tok.as_bytes()
                }) {
                    let end = cursor + tok.len();
                    if cursor == match_start {
                        return end == match_end
                            && self.safe_set.contains(&text[match_start..match_end]);
                    }
                    cursor = end;
                    if cursor > match_start {
                        return false;
                    }
                    continue;
                }
            }
            cursor += 1;
        }
        false
    }

    fn is_valid_extension(&self, text: &str, split_pos: usize, delim_span: (usize, usize)) -> bool {
        match self.side {
            SplitSide::After => {
                split_pos == delim_span.1
                    && self.verify_match_in_window(text, delim_span.0, delim_span.1)
            }
            SplitSide::Before => {
                let bytes = text.as_bytes();
                if split_pos >= bytes.len()
                    || !self.safe_first_byte_mask[usize::from(bytes[split_pos])]
                {
                    return false;
                }
                self.safe_delims.iter().any(|delim| {
                    let end = split_pos + delim.len();
                    end <= bytes.len()
                        && &bytes[split_pos..end] == delim.as_bytes()
                        && self.verify_match_in_window(text, split_pos, end)
                })
            }
        }
    }

    fn last_safe_split(&self, text: &str, min_pos: usize) -> Option<(usize, (usize, usize))> {
        let bytes = text.as_bytes();
        if bytes.len() < min_pos {
            return None;
        }
        for pos in (0..bytes.len()).rev() {
            if !self.safe_first_byte_mask[usize::from(bytes[pos])] {
                continue;
            }
            for delim in &self.safe_delims {
                let end = pos + delim.len();
                if end > bytes.len() || &bytes[pos..end] != delim.as_bytes() {
                    continue;
                }
                let split_pos = match self.side {
                    SplitSide::After => end,
                    SplitSide::Before => pos,
                };
                if split_pos < min_pos {
                    continue;
                }
                if self.side == SplitSide::Before && (split_pos == 0 || split_pos >= bytes.len()) {
                    continue;
                }
                if self.verify_match_in_window(text, pos, end) {
                    return Some((split_pos, (pos, end)));
                }
            }
        }
        None
    }
}

#[derive(Debug)]
enum TokenizerProfile {
    Supported(BoundarySpec),
    Unsupported,
}

struct CachedProfile {
    weak_tok: Weak<Tokenizer>,
    profile: Arc<TokenizerProfile>,
}

struct CacheEntry {
    tokenizer_ptr: usize,
    weak_tok: Weak<Tokenizer>,
    add_special_tokens: bool,
    head_sig: u64,
    tail_sig: u64,
    prefix: Box<str>,
    tokens: Arc<[u32]>,
    boundary: Option<(usize, usize)>,
}

#[derive(Default)]
struct CacheState {
    entries: VecDeque<CacheEntry>,
    total_tokens: usize,
    hits: u64,
    misses: u64,
}

pub(crate) struct PrefillTokenCache {
    enabled: bool,
    min_prompt_bytes: usize,
    max_entries: usize,
    max_total_tokens: usize,
    profiles: Mutex<HashMap<(usize, bool), CachedProfile>>,
    state: Mutex<CacheState>,
}

pub(crate) fn parse_cache_enabled(raw: Option<&str>) -> bool {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

fn cache_enabled_from_env() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = std::env::var(TOKEN_PREFIX_CACHE_ENV).ok();
        parse_cache_enabled(raw.as_deref())
    })
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn fingerprint_head(bytes: &[u8], len: usize) -> u64 {
    let end = len.min(FINGERPRINT_WINDOW_BYTES);
    fnv1a(&bytes[..end])
}

fn fingerprint_tail(bytes: &[u8], len: usize) -> u64 {
    let start = len.saturating_sub(FINGERPRINT_WINDOW_BYTES);
    fnv1a(&bytes[start..len])
}

fn encode_ids(
    tokenizer: &Tokenizer,
    text: &str,
    add_special_tokens: bool,
) -> anyhow::Result<Vec<u32>> {
    let encoding = tokenizer
        .encode_fast(text, add_special_tokens)
        .map_err(anyhow::Error::msg)?;
    Ok(encoding.get_ids().to_vec())
}

fn infer_combine_mode(
    tokenizer: &Tokenizer,
    part_a: &str,
    part_b: &str,
    add_special_tokens: bool,
) -> Option<SuffixCombine> {
    let full = encode_ids(tokenizer, &format!("{part_a}{part_b}"), add_special_tokens).ok()?;
    let a_ids = encode_ids(tokenizer, part_a, add_special_tokens).ok()?;
    let a_repeat = encode_ids(tokenizer, part_a, add_special_tokens).ok()?;
    if a_ids != a_repeat {
        return None;
    }
    let b_ids = encode_ids(tokenizer, part_b, false).ok()?;
    if SuffixCombine::Direct.combine(&a_ids, &b_ids).as_ref() == Some(&full) {
        return Some(SuffixCombine::Direct);
    }
    if !add_special_tokens || full.len() != a_ids.len() + b_ids.len() {
        return None;
    }
    let a_plain = encode_ids(tokenizer, part_a, false).ok()?;
    for trailing_len in 1..=a_ids.len().saturating_sub(a_plain.len()) {
        let trailing: Box<[u32]> = a_ids[a_ids.len() - trailing_len..].into();
        let mode = SuffixCombine::ReappendTrailing(trailing);
        if mode.combine(&a_ids, &b_ids).as_ref() == Some(&full) {
            return Some(mode);
        }
    }
    None
}

fn verify_three_way_probe(
    tokenizer: &Tokenizer,
    part_a: &str,
    part_b: &str,
    part_c: &str,
    add_special_tokens: bool,
    mode: &SuffixCombine,
) -> bool {
    let Ok(a_ids) = encode_ids(tokenizer, part_a, add_special_tokens) else {
        return false;
    };
    let Ok(b_ids) = encode_ids(tokenizer, part_b, false) else {
        return false;
    };
    let Ok(c_ids) = encode_ids(tokenizer, part_c, false) else {
        return false;
    };
    let Ok(ab_expected) = encode_ids(tokenizer, &format!("{part_a}{part_b}"), add_special_tokens)
    else {
        return false;
    };
    let Some(ab_actual) = mode.combine(&a_ids, &b_ids) else {
        return false;
    };
    if ab_actual != ab_expected {
        return false;
    }
    let Ok(abc_expected) = encode_ids(
        tokenizer,
        &format!("{part_a}{part_b}{part_c}"),
        add_special_tokens,
    ) else {
        return false;
    };
    mode.combine(&ab_actual, &c_ids).as_ref() == Some(&abc_expected)
}

fn verify_side_on_delims(
    tokenizer: &Tokenizer,
    sample_delims: &[&str],
    add_special_tokens: bool,
    side: SplitSide,
) -> Option<SuffixCombine> {
    let first = *sample_delims.first()?;
    let (p1_a, p1_b, p1_c) = match side {
        SplitSide::After => (
            format!("{PROBE_TEXT_A}{first}"),
            format!("{PROBE_TEXT_B}{first}"),
            PROBE_TEXT_C.to_string(),
        ),
        SplitSide::Before => (
            PROBE_TEXT_A.to_string(),
            format!("{first}{PROBE_TEXT_B}"),
            format!("{first}{PROBE_TEXT_C}"),
        ),
    };
    let mode = infer_combine_mode(tokenizer, &p1_a, &p1_b, add_special_tokens)?;
    if !verify_three_way_probe(tokenizer, &p1_a, &p1_b, &p1_c, add_special_tokens, &mode) {
        return None;
    }
    for &delim in sample_delims {
        let (a1, b1, c1, a2, b2, c2) = match side {
            SplitSide::After => (
                format!("{PROBE_TEXT_A}{delim}"),
                format!("{PROBE_TEXT_B}{delim}"),
                PROBE_TEXT_C.to_string(),
                format!("{delim}{PROBE_TEXT_A}{delim}"),
                format!("{PROBE_SPACED_B}{delim}"),
                PROBE_SPACED_B.to_string(),
            ),
            SplitSide::Before => (
                PROBE_TEXT_A.to_string(),
                format!("{delim}{PROBE_TEXT_B}"),
                format!("{delim}{PROBE_TEXT_C}"),
                format!("{delim}{PROBE_TEXT_A}"),
                format!("{delim}{PROBE_SPACED_B}"),
                format!("{delim}{PROBE_SPACED_B}"),
            ),
        };
        if !verify_three_way_probe(tokenizer, &a1, &b1, &c1, add_special_tokens, &mode)
            || !verify_three_way_probe(tokenizer, &a2, &b2, &c2, add_special_tokens, &mode)
        {
            return None;
        }
    }
    Some(mode)
}

fn build_profile(tokenizer: &Tokenizer, add_special_tokens: bool) -> TokenizerProfile {
    let decoder = tokenizer.get_added_tokens_decoder();
    if decoder.is_empty() {
        return TokenizerProfile::Unsupported;
    }
    let mut all_added: Vec<String> = decoder
        .values()
        .filter(|tok| !tok.content.is_empty())
        .map(|tok| tok.content.clone())
        .collect();
    all_added.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    all_added.dedup();
    if all_added.is_empty() {
        return TokenizerProfile::Unsupported;
    }

    let mut safe_delims: Vec<String> = decoder
        .values()
        .filter(|tok| {
            !tok.lstrip
                && !tok.rstrip
                && !tok.single_word
                && !tok.content.is_empty()
                && (tok.special || !tok.normalized)
        })
        .map(|tok| tok.content.clone())
        .collect();
    if safe_delims.is_empty() {
        safe_delims = decoder
            .values()
            .filter(|tok| {
                !tok.lstrip
                    && !tok.rstrip
                    && !tok.single_word
                    && !tok.content.is_empty()
                    && tok.content.is_ascii()
            })
            .map(|tok| tok.content.clone())
            .collect();
    }
    safe_delims.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    safe_delims.dedup();
    if safe_delims.is_empty() {
        return TokenizerProfile::Unsupported;
    }

    let mut samples: Vec<&str> = Vec::with_capacity(MAX_SELF_CHECK_DELIMS);
    samples.push(safe_delims[0].as_str());
    if safe_delims.len() > 1 {
        samples.push(safe_delims[safe_delims.len() - 1].as_str());
    }

    let resolved = [SplitSide::After, SplitSide::Before]
        .into_iter()
        .find_map(|side| {
            verify_side_on_delims(tokenizer, &samples, add_special_tokens, side)
                .map(|combine| (side, combine))
        });
    let Some((side, combine)) = resolved else {
        return TokenizerProfile::Unsupported;
    };

    let max_added_len = all_added.iter().map(String::len).max().unwrap_or(0);
    let mut first_byte_mask = [false; 256];
    for tok in &all_added {
        first_byte_mask[usize::from(tok.as_bytes()[0])] = true;
    }
    let mut safe_first_byte_mask = [false; 256];
    for tok in &safe_delims {
        safe_first_byte_mask[usize::from(tok.as_bytes()[0])] = true;
    }
    let safe_set: HashSet<String> = safe_delims.iter().cloned().collect();

    TokenizerProfile::Supported(BoundarySpec {
        all_added,
        safe_delims,
        safe_set,
        max_added_len,
        first_byte_mask,
        safe_first_byte_mask,
        side,
        combine,
    })
}

enum LookupOutcome {
    ExactHit(Arc<[u32]>),
    PrefixHit {
        prefix_len: usize,
        tokens: Arc<[u32]>,
    },
    Miss,
}

impl Default for PrefillTokenCache {
    fn default() -> Self {
        Self::new(
            cache_enabled_from_env(),
            MIN_CACHE_PROMPT_BYTES,
            MAX_ENTRIES,
            MAX_TOTAL_TOKENS,
        )
    }
}

impl PrefillTokenCache {
    pub(crate) fn new(
        enabled: bool,
        min_prompt_bytes: usize,
        max_entries: usize,
        max_total_tokens: usize,
    ) -> Self {
        Self {
            enabled,
            min_prompt_bytes,
            max_entries,
            max_total_tokens,
            profiles: Mutex::new(HashMap::new()),
            state: Mutex::new(CacheState::default()),
        }
    }

    fn profile_for(
        &self,
        tokenizer: &Arc<Tokenizer>,
        add_special_tokens: bool,
    ) -> Arc<TokenizerProfile> {
        let ptr = Arc::as_ptr(tokenizer) as usize;
        let key = (ptr, add_special_tokens);
        {
            let mut profiles = self.profiles.lock().unwrap();
            profiles.retain(|_, cached| cached.weak_tok.strong_count() > 0);
            if let Some(cached) = profiles.get(&key) {
                if cached
                    .weak_tok
                    .upgrade()
                    .is_some_and(|strong| Arc::ptr_eq(&strong, tokenizer))
                {
                    return Arc::clone(&cached.profile);
                }
            }
        }
        let built = Arc::new(build_profile(tokenizer, add_special_tokens));
        let mut profiles = self.profiles.lock().unwrap();
        profiles.insert(
            key,
            CachedProfile {
                weak_tok: Arc::downgrade(tokenizer),
                profile: Arc::clone(&built),
            },
        );
        built
    }

    fn lookup(
        &self,
        tokenizer: &Arc<Tokenizer>,
        text: &str,
        add_special_tokens: bool,
        profile: &TokenizerProfile,
    ) -> LookupOutcome {
        let ptr = Arc::as_ptr(tokenizer) as usize;
        let bytes = text.as_bytes();
        let mut state = self.state.lock().unwrap();

        let mut i = 0;
        while i < state.entries.len() {
            if state.entries[i].weak_tok.strong_count() == 0 {
                let removed = state.entries.remove(i).unwrap();
                state.total_tokens = state.total_tokens.saturating_sub(removed.tokens.len());
            } else {
                i += 1;
            }
        }

        let mut best: Option<(usize, usize, bool)> = None;
        for (idx, entry) in state.entries.iter().enumerate() {
            if entry.tokenizer_ptr != ptr || entry.add_special_tokens != add_special_tokens {
                continue;
            }
            let plen = entry.prefix.len();
            if plen > bytes.len() {
                continue;
            }
            if best.is_some_and(|(_, best_len, _)| plen <= best_len) {
                continue;
            }
            if fingerprint_head(bytes, plen) != entry.head_sig
                || fingerprint_tail(bytes, plen) != entry.tail_sig
            {
                continue;
            }
            if !entry
                .weak_tok
                .upgrade()
                .is_some_and(|strong| Arc::ptr_eq(&strong, tokenizer))
            {
                continue;
            }
            if plen == bytes.len() {
                if text == entry.prefix.as_ref() {
                    best = Some((idx, plen, true));
                    break;
                }
                continue;
            }
            let (Some(delim_span), TokenizerProfile::Supported(spec)) = (entry.boundary, profile)
            else {
                continue;
            };
            if text.starts_with(entry.prefix.as_ref())
                && spec.is_valid_extension(text, plen, delim_span)
            {
                best = Some((idx, plen, false));
            }
        }

        if let Some((idx, prefix_len, exact)) = best {
            let entry = state.entries.remove(idx).unwrap();
            let tokens = Arc::clone(&entry.tokens);
            state.entries.push_back(entry);
            state.hits += 1;
            if exact {
                LookupOutcome::ExactHit(tokens)
            } else {
                LookupOutcome::PrefixHit { prefix_len, tokens }
            }
        } else {
            state.misses += 1;
            LookupOutcome::Miss
        }
    }

    fn insert(
        &self,
        tokenizer: &Arc<Tokenizer>,
        add_special_tokens: bool,
        prefix: &str,
        tokens: Arc<[u32]>,
        boundary: Option<(usize, usize)>,
    ) {
        let token_len = tokens.len();
        if self.max_entries == 0 || token_len > self.max_total_tokens || prefix.is_empty() {
            return;
        }
        let ptr = Arc::as_ptr(tokenizer) as usize;
        let bytes = prefix.as_bytes();
        let head_sig = fingerprint_head(bytes, bytes.len());
        let tail_sig = fingerprint_tail(bytes, bytes.len());

        let mut state = self.state.lock().unwrap();
        if let Some(existing_idx) = state.entries.iter().position(|entry| {
            entry.tokenizer_ptr == ptr
                && entry.add_special_tokens == add_special_tokens
                && entry.prefix.len() == bytes.len()
                && entry.head_sig == head_sig
                && entry.tail_sig == tail_sig
                && entry.prefix.as_ref() == prefix
                && entry
                    .weak_tok
                    .upgrade()
                    .is_some_and(|strong| Arc::ptr_eq(&strong, tokenizer))
        }) {
            let removed = state.entries.remove(existing_idx).unwrap();
            state.total_tokens = state.total_tokens.saturating_sub(removed.tokens.len());
        }

        while state.entries.len() >= self.max_entries
            || state.total_tokens.saturating_add(token_len) > self.max_total_tokens
        {
            let Some(evicted) = state.entries.pop_front() else {
                break;
            };
            state.total_tokens = state.total_tokens.saturating_sub(evicted.tokens.len());
        }

        state.total_tokens += token_len;
        state.entries.push_back(CacheEntry {
            tokenizer_ptr: ptr,
            weak_tok: Arc::downgrade(tokenizer),
            add_special_tokens,
            head_sig,
            tail_sig,
            prefix: prefix.into(),
            tokens,
            boundary,
        });
    }

    pub(crate) fn encode(
        &self,
        tokenizer: &Arc<Tokenizer>,
        text: &str,
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<u32>> {
        if !self.enabled || text.len() < self.min_prompt_bytes {
            return encode_ids(tokenizer, text, add_special_tokens);
        }

        let profile = self.profile_for(tokenizer, add_special_tokens);
        let outcome = self.lookup(tokenizer, text, add_special_tokens, &profile);

        match (&*profile, outcome) {
            (_, LookupOutcome::ExactHit(tokens)) => Ok(tokens.to_vec()),
            (
                TokenizerProfile::Unsupported,
                LookupOutcome::Miss | LookupOutcome::PrefixHit { .. },
            ) => {
                let ids = encode_ids(tokenizer, text, add_special_tokens)?;
                self.insert(
                    tokenizer,
                    add_special_tokens,
                    text,
                    Arc::from(ids.as_slice()),
                    None,
                );
                Ok(ids)
            }
            (
                TokenizerProfile::Supported(spec),
                LookupOutcome::PrefixHit {
                    prefix_len,
                    tokens: cached_tokens,
                },
            ) => {
                let next_cut = spec.last_safe_split(text, self.min_prompt_bytes);
                if let Some((cut_pos, delim_span)) = next_cut.filter(|(pos, _)| *pos > prefix_len) {
                    let mid_ids = encode_ids(tokenizer, &text[prefix_len..cut_pos], false)?;
                    let Some(up_to_cut) = spec.combine.combine(&cached_tokens, &mid_ids) else {
                        return encode_ids(tokenizer, text, add_special_tokens);
                    };
                    self.insert(
                        tokenizer,
                        add_special_tokens,
                        &text[..cut_pos],
                        Arc::from(up_to_cut.as_slice()),
                        Some(delim_span),
                    );
                    if cut_pos == text.len() {
                        return Ok(up_to_cut);
                    }
                    let tail_ids = encode_ids(tokenizer, &text[cut_pos..], false)?;
                    if let Some(full) = spec.combine.combine(&up_to_cut, &tail_ids) {
                        Ok(full)
                    } else {
                        encode_ids(tokenizer, text, add_special_tokens)
                    }
                } else {
                    let tail_ids = encode_ids(tokenizer, &text[prefix_len..], false)?;
                    if let Some(full) = spec.combine.combine(&cached_tokens, &tail_ids) {
                        Ok(full)
                    } else {
                        encode_ids(tokenizer, text, add_special_tokens)
                    }
                }
            }
            (TokenizerProfile::Supported(spec), LookupOutcome::Miss) => {
                if let Some((cut_pos, delim_span)) =
                    spec.last_safe_split(text, self.min_prompt_bytes)
                {
                    let head_ids = encode_ids(tokenizer, &text[..cut_pos], add_special_tokens)?;
                    self.insert(
                        tokenizer,
                        add_special_tokens,
                        &text[..cut_pos],
                        Arc::from(head_ids.as_slice()),
                        Some(delim_span),
                    );
                    if cut_pos == text.len() {
                        return Ok(head_ids);
                    }
                    let tail_ids = encode_ids(tokenizer, &text[cut_pos..], false)?;
                    if let Some(full) = spec.combine.combine(&head_ids, &tail_ids) {
                        Ok(full)
                    } else {
                        encode_ids(tokenizer, text, add_special_tokens)
                    }
                } else {
                    let ids = encode_ids(tokenizer, text, add_special_tokens)?;
                    self.insert(
                        tokenizer,
                        add_special_tokens,
                        text,
                        Arc::from(ids.as_slice()),
                        None,
                    );
                    Ok(ids)
                }
            }
        }
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, usize, u64, u64) {
        let state = self.state.lock().unwrap();
        (
            state.entries.len(),
            state.total_tokens,
            state.hits,
            state.misses,
        )
    }
}

static GLOBAL_TOKEN_CACHE: LazyLock<PrefillTokenCache> = LazyLock::new(PrefillTokenCache::default);

pub(crate) fn encode_prompt_cached(
    tokenizer: &Arc<Tokenizer>,
    text: &str,
    add_special_tokens: bool,
) -> anyhow::Result<Vec<u32>> {
    GLOBAL_TOKEN_CACHE.encode(tokenizer, text, add_special_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use tokenizers::{
        models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel,
        processors::template::TemplateProcessing, AddedToken,
    };

    const TARGET_MULTI_TURN_CHARS: usize = 180_000;
    const MULTI_TURN_ROUNDS: usize = 20;

    fn chat_bpe_tokenizer(
        special_delims: &[&str],
        with_bos: bool,
        with_eos: bool,
    ) -> Arc<Tokenizer> {
        let mut vocab = ahash::AHashMap::new();
        let alphabet = ByteLevel::alphabet();
        for (idx, ch) in alphabet.into_iter().enumerate() {
            vocab.insert(ch.to_string(), idx as u32);
        }
        let mut merges = Vec::new();
        let common_pairs = [
            ("\u{0120}", "t"),
            ("t", "h"),
            ("\u{0120}t", "h"),
            ("\u{0120}th", "e"),
            ("i", "n"),
            ("in", "g"),
            ("e", "r"),
            ("o", "n"),
            ("a", "n"),
            ("r", "e"),
            ("\u{0120}", "a"),
            ("\u{0120}a", "n"),
            ("\u{0120}an", "d"),
            ("s", "y"),
            ("sy", "s"),
            ("sys", "t"),
            ("syst", "e"),
            ("syste", "m"),
            ("a", "s"),
            ("as", "s"),
            ("ass", "i"),
            ("assi", "s"),
            ("assis", "t"),
            ("assist", "a"),
            ("assista", "n"),
            ("assistan", "t"),
            ("u", "s"),
            ("us", "e"),
            ("use", "r"),
            ("c", "o"),
            ("co", "n"),
            ("con", "t"),
            ("cont", "e"),
            ("conte", "x"),
            ("contex", "t"),
        ];
        let mut next_id = vocab.len() as u32;
        for (lhs, rhs) in common_pairs {
            let merged = format!("{lhs}{rhs}");
            if !vocab.contains_key(&merged) {
                vocab.insert(merged, next_id);
                merges.push((lhs.to_string(), rhs.to_string()));
                next_id += 1;
            }
        }

        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .expect("build test BPE");
        let mut tok = Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));

        let mut added: Vec<AddedToken> = special_delims
            .iter()
            .map(|&s| AddedToken::from(s, true))
            .collect();
        added.push(AddedToken::from("<|bos|>", true));
        added.push(AddedToken::from("<|eos|>", true));
        tok.add_special_tokens(&added);

        if with_bos || with_eos {
            let bos_id = tok.token_to_id("<|bos|>").unwrap();
            let eos_id = tok.token_to_id("<|eos|>").unwrap();
            let mut single = Vec::new();
            let mut special = Vec::new();
            if with_bos {
                single.push("<|bos|>");
                special.push(("<|bos|>", bos_id));
            }
            single.push("$A");
            if with_eos {
                single.push("<|eos|>");
                special.push(("<|eos|>", eos_id));
            }
            let processor = TemplateProcessing::builder()
                .try_single(single.join(" "))
                .unwrap()
                .special_tokens(special)
                .build()
                .unwrap();
            tok.with_post_processor(Some(processor));
        }

        Arc::new(tok)
    }

    fn build_turn_body(turn: usize, target_bytes: usize) -> String {
        let seed = format!(
            "Turn {turn}: analyzing SM70 Volta tensor core tiling, KVCache block alignment, \
             and Unicode segments \u{4e2d}\u{6587}\u{6d4b}\u{8bd5} \u{1f680} with tricky BPE \
             merges like the assistant context system user ing er on. "
        );
        let repeats = target_bytes.div_ceil(seed.len()).max(1);
        let mut out = seed.repeat(repeats);
        out.truncate(
            out.floor_char_boundary(target_bytes.min(out.len()))
                .max(seed.len()),
        );
        out
    }

    #[test]
    fn incremental_multi_turn_180k_exact_token_identity_across_chat_formats() {
        let formats: &[(&str, &[&str], &str, &str, &str, bool, bool)] = &[
            (
                "qwen_chatml",
                &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
                "<|im_start|>user\n",
                "<|im_end|>\n<|im_start|>assistant\n",
                "<|im_end|>\n",
                false,
                false,
            ),
            (
                "glm5_chat",
                &[
                    "[gMASK]",
                    "<sop>",
                    "<|system|>",
                    "<|user|>",
                    "<|assistant|>",
                    "<think>",
                ],
                "<|user|>",
                "<|assistant|><think>",
                "",
                false,
                false,
            ),
            (
                "deepseek41_chat",
                &[
                    "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
                    "<\u{ff5c}User\u{ff5c}>",
                    "<\u{ff5c}Assistant\u{ff5c}>",
                    "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
                ],
                "<\u{ff5c}User\u{ff5c}>",
                "<\u{ff5c}Assistant\u{ff5c}>",
                "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
                true,
                false,
            ),
            (
                "llama_bos_eos",
                &["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
                "<|start_header_id|>user<|end_header_id|>\n\n",
                "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                "<|eot_id|>",
                true,
                true,
            ),
        ];

        let per_turn_bytes = TARGET_MULTI_TURN_CHARS / MULTI_TURN_ROUNDS;
        for &(name, delims, user_open, asst_open, turn_close, with_bos, with_eos) in formats {
            let tokenizer = chat_bpe_tokenizer(delims, with_bos, with_eos);
            for add_special in [false, true] {
                let cache = PrefillTokenCache::new(
                    true,
                    MIN_CACHE_PROMPT_BYTES,
                    MAX_ENTRIES,
                    MAX_TOTAL_TOKENS,
                );
                let mut history = String::with_capacity(TARGET_MULTI_TURN_CHARS + 4096);
                let mut cached_elapsed = std::time::Duration::ZERO;
                let mut full_elapsed = std::time::Duration::ZERO;

                for turn in 0..MULTI_TURN_ROUNDS {
                    let user_msg = build_turn_body(turn * 2, per_turn_bytes / 2);
                    let prompt = format!("{history}{user_open}{user_msg}{asst_open}");

                    let t0 = Instant::now();
                    let actual = cache.encode(&tokenizer, &prompt, add_special).unwrap();
                    cached_elapsed += t0.elapsed();

                    let t1 = Instant::now();
                    let expected = tokenizer
                        .encode_fast(prompt.as_str(), add_special)
                        .unwrap()
                        .get_ids()
                        .to_vec();
                    full_elapsed += t1.elapsed();

                    assert_eq!(
                        actual, expected,
                        "mismatch on format={name} add_special={add_special} turn={turn}"
                    );

                    let asst_reply = build_turn_body(turn * 2 + 1, per_turn_bytes / 2);
                    history.push_str(user_open);
                    history.push_str(&user_msg);
                    history.push_str(asst_open);
                    history.push_str(&asst_reply);
                    history.push_str(turn_close);
                }

                assert!(
                    history.len() >= TARGET_MULTI_TURN_CHARS,
                    "expected >= 180K conversation chars, got {}",
                    history.len()
                );
                let (_, _, hits, misses) = cache.stats();
                assert_eq!(misses, 1, "format={name} add_special={add_special}");
                assert_eq!(
                    hits,
                    (MULTI_TURN_ROUNDS - 1) as u64,
                    "format={name} add_special={add_special}"
                );
                assert!(
                    cached_elapsed < full_elapsed,
                    "expected cached multi-turn ({cached_elapsed:?}) < uncached ({full_elapsed:?}) for {name}"
                );
            }
        }
    }

    #[test]
    fn overlapping_and_whitespace_stripping_added_tokens_preserve_exactness() {
        let tokenizer = chat_bpe_tokenizer(&["<|sep|>", "<|sep|>extended"], true, false);
        let mut raw = (*tokenizer).clone();
        raw.add_tokens(&[
            AddedToken::from("<|lstrip|>", false).lstrip(true),
            AddedToken::from("<|rstrip|>", false).rstrip(true),
            AddedToken::from("<|word|>", false).single_word(true),
        ]);
        let tokenizer = Arc::new(raw);
        let cache = PrefillTokenCache::new(true, 64, MAX_ENTRIES, MAX_TOTAL_TOKENS);

        let base = format!("{}<|sep|>", "alpha beta gamma ".repeat(10));
        let extended = format!("{base}extended tail words here");
        let normal_followup = format!("{base} normal tail <|lstrip|> foo <|rstrip|> bar <|word|>");

        let base_ids = cache.encode(&tokenizer, &base, true).unwrap();
        assert_eq!(
            base_ids,
            tokenizer
                .encode_fast(base.as_str(), true)
                .unwrap()
                .get_ids()
        );

        // Extending `<|sep|>` with `extended` forms `<|sep|>extended`, so the straddle guard must reject splitting after `<|sep|>`.
        let ext_ids = cache.encode(&tokenizer, &extended, true).unwrap();
        assert_eq!(
            ext_ids,
            tokenizer
                .encode_fast(extended.as_str(), true)
                .unwrap()
                .get_ids()
        );

        let norm_ids = cache.encode(&tokenizer, &normal_followup, true).unwrap();
        assert_eq!(
            norm_ids,
            tokenizer
                .encode_fast(normal_followup.as_str(), true)
                .unwrap()
                .get_ids()
        );
    }

    #[test]
    fn lru_eviction_enforces_entry_and_token_caps() {
        let tokenizer = chat_bpe_tokenizer(&["<|im_end|>"], false, false);
        let cache = PrefillTokenCache::new(true, 32, 3, 240);

        for idx in 0..6 {
            let prompt = format!(
                "session-{idx}: {}<|im_end|>tail",
                "token ".repeat(20 + idx * 3)
            );
            let actual = cache.encode(&tokenizer, &prompt, false).unwrap();
            let expected = tokenizer
                .encode_fast(prompt.as_str(), false)
                .unwrap()
                .get_ids()
                .to_vec();
            assert_eq!(actual, expected);
            let (entries, total_tokens, _, _) = cache.stats();
            assert!(entries <= 3);
            assert!(total_tokens <= 240);
        }
    }

    #[test]
    fn short_prompts_and_env_flag_parsing_behave_as_expected() {
        assert!(parse_cache_enabled(None));
        assert!(parse_cache_enabled(Some("")));
        assert!(parse_cache_enabled(Some("1")));
        assert!(parse_cache_enabled(Some("true")));
        assert!(!parse_cache_enabled(Some("0")));
        assert!(!parse_cache_enabled(Some("FALSE")));
        assert!(!parse_cache_enabled(Some("off")));
        assert!(!parse_cache_enabled(Some("no")));

        let tokenizer = chat_bpe_tokenizer(&["<|im_end|>"], true, false);
        let cache = PrefillTokenCache::new(true, MIN_CACHE_PROMPT_BYTES, 8, 4096);
        let short = "short<|im_end|>prompt";
        let ids = cache.encode(&tokenizer, short, true).unwrap();
        assert_eq!(ids, tokenizer.encode_fast(short, true).unwrap().get_ids());
        assert_eq!(cache.stats(), (0, 0, 0, 0));
    }
}
