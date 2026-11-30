//! Incremental `<tool_call>` and JSON lexer with schema-guided draft boosting and tail sanitization.

use std::sync::Arc;

use llguidance::{
    toktrie::{TokEnv, TokTrie},
    ParserFactory,
};
use serde_json::Value;

use crate::tools::{QWEN_TOOL_CALL_CLOSE, QWEN_TOOL_CALL_OPEN};

const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";
const GLM_ARG_KEY_OPEN: &str = "<arg_key>";
const GLM_ARG_KEY_CLOSE: &str = "</arg_key>";
const GLM_ARG_VALUE_OPEN: &str = "<arg_value>";
const GLM_ARG_VALUE_CLOSE: &str = "</arg_value>";
const FUNCTION_OPEN: &str = "<function=";
const TAG_TAIL_CAP: usize = 32;
const BITMASK_CAP: usize = 64;
const CONTROL_SPACE_MIN: u8 = 0x20;

const PREMATURE_TURN_TAGS: &[&str] = &[
    "<|endoftext|>",
    "<|im_end|>",
    "<|im_start|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "</s>",
    "<|observation|>",
    "<|user|>",
    "<|system|>",
    "<|assistant|>",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecialTokKind {
    Normal,
    ToolCallOpen,
    ToolCallClose,
    ThinkOpen,
    ThinkClose,
    ArgKeyOpen,
    ArgKeyClose,
    ArgValueOpen,
    ArgValueClose,
    PrematureTurnEnd,
}

pub struct ToolDraftVocab {
    tok_env: TokEnv,
    special: Vec<SpecialTokKind>,
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
    arg_key_open_id: Option<u32>,
    arg_key_close_tokens: Vec<u32>,
    arg_value_open_tokens: Vec<u32>,
    arg_value_close_tokens: Vec<u32>,
    quote_tokens: Vec<u32>,
    rbracket_tokens: Vec<u32>,
    rbrace_tokens: Vec<u32>,
    tool_call_close_tokens: Vec<u32>,
    newline_tokens: Vec<u32>,
    space_tokens: Vec<u32>,
}

impl std::fmt::Debug for ToolDraftVocab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolDraftVocab")
            .field("vocab_size", &self.special.len())
            .finish()
    }
}

impl ToolDraftVocab {
    pub fn from_llg(factory: &ParserFactory, default_eos: &[u32]) -> Self {
        Self::from_tok_env(factory.tok_env().clone(), default_eos)
    }

    pub fn from_tok_env(tok_env: TokEnv, default_eos: &[u32]) -> Self {
        let trie = tok_env.tok_trie();
        let vocab_size = trie.vocab_size();
        let trie_eos = trie.eos_token();
        let mut special = vec![SpecialTokKind::Normal; vocab_size];
        let mut think_open_id = None;
        let mut think_close_id = None;
        let mut arg_key_open_id = None;

        for idx in 0..vocab_size {
            let tok = idx as u32;
            if tok == trie_eos || default_eos.contains(&tok) {
                special[idx] = SpecialTokKind::PrematureTurnEnd;
                continue;
            }
            let raw = trie.token(tok);
            let is_spec = trie.is_special_token(tok)
                || raw.first().copied() == Some(TokTrie::SPECIAL_TOKEN_MARKER);
            let spelling = if is_spec && !raw.is_empty() {
                std::str::from_utf8(&raw[1..]).ok()
            } else {
                std::str::from_utf8(raw).ok()
            };
            let Some(text) = spelling else {
                if is_spec {
                    special[idx] = SpecialTokKind::PrematureTurnEnd;
                }
                continue;
            };
            if text == QWEN_TOOL_CALL_OPEN {
                special[idx] = SpecialTokKind::ToolCallOpen;
            } else if text == QWEN_TOOL_CALL_CLOSE {
                special[idx] = SpecialTokKind::ToolCallClose;
            } else if text == THINK_OPEN_TAG {
                special[idx] = SpecialTokKind::ThinkOpen;
                if is_spec || think_open_id.is_none() {
                    think_open_id = Some(tok);
                }
            } else if text == THINK_CLOSE_TAG {
                special[idx] = SpecialTokKind::ThinkClose;
                if is_spec || think_close_id.is_none() {
                    think_close_id = Some(tok);
                }
            } else if PREMATURE_TURN_TAGS.contains(&text) {
                special[idx] = SpecialTokKind::PrematureTurnEnd;
            } else if is_spec {
                match text {
                    GLM_ARG_KEY_OPEN => {
                        special[idx] = SpecialTokKind::ArgKeyOpen;
                        arg_key_open_id = Some(tok);
                    }
                    GLM_ARG_KEY_CLOSE => special[idx] = SpecialTokKind::ArgKeyClose,
                    GLM_ARG_VALUE_OPEN => special[idx] = SpecialTokKind::ArgValueOpen,
                    GLM_ARG_VALUE_CLOSE => special[idx] = SpecialTokKind::ArgValueClose,
                    _ => special[idx] = SpecialTokKind::PrematureTurnEnd,
                }
            }
        }

        let special_or_bytes = |tag: &str| -> Vec<u32> {
            trie.get_special_token(tag)
                .map(|id| vec![id])
                .unwrap_or_else(|| tok_env.tokenize_bytes(tag.as_bytes()))
        };
        let tool_call_close_tokens = special_or_bytes(QWEN_TOOL_CALL_CLOSE);
        let arg_key_close_tokens = special_or_bytes(GLM_ARG_KEY_CLOSE);
        let arg_value_open_tokens = special_or_bytes(GLM_ARG_VALUE_OPEN);
        let arg_value_close_tokens = special_or_bytes(GLM_ARG_VALUE_CLOSE);

        let quote_tokens = tok_env.tokenize_bytes(b"\"");
        let rbracket_tokens = tok_env.tokenize_bytes(b"]");
        let rbrace_tokens = tok_env.tokenize_bytes(b"}");
        let newline_tokens = tok_env.tokenize_bytes(b"\n");
        let space_tokens = tok_env.tokenize_bytes(b" ");

        Self {
            tok_env,
            special,
            think_open_id,
            think_close_id,
            arg_key_open_id,
            arg_key_close_tokens,
            arg_value_open_tokens,
            arg_value_close_tokens,
            quote_tokens,
            rbracket_tokens,
            rbrace_tokens,
            tool_call_close_tokens,
            newline_tokens,
            space_tokens,
        }
    }

    #[inline]
    fn special_kind(&self, tok: u32) -> SpecialTokKind {
        self.special
            .get(tok as usize)
            .copied()
            .unwrap_or(SpecialTokKind::PrematureTurnEnd)
    }

    #[inline]
    fn normal_bytes(&self, tok: u32) -> &[u8] {
        let trie = self.tok_env.tok_trie();
        if (tok as usize) >= trie.vocab_size() {
            return &[];
        }
        let raw = trie.token(tok);
        if raw.first().copied() == Some(TokTrie::SPECIAL_TOKEN_MARKER) {
            &raw[1..]
        } else {
            raw
        }
    }

    #[inline]
    pub fn tokenize_str(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        self.tok_env.tokenize_bytes(text.as_bytes())
    }

    fn prompt_ends_in_think(&self, prompt_tokens: &[u32]) -> bool {
        let (Some(open), Some(close)) = (self.think_open_id, self.think_close_id) else {
            return false;
        };
        let last_open = prompt_tokens.iter().rposition(|&t| t == open);
        let last_close = prompt_tokens.iter().rposition(|&t| t == close);
        match (last_open, last_close) {
            (Some(o), Some(c)) => o > c,
            (Some(_), None) => true,
            (None, _) => false,
        }
    }

    fn closing_fill_for(&self, snap: &LexerCore, count: usize, fallback: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(count);
        if snap.in_json_mode() {
            if snap.in_string {
                out.extend_from_slice(&self.quote_tokens);
            }
            for _ in 0..snap.bracket_depth {
                if out.len() >= count {
                    break;
                }
                out.extend_from_slice(&self.rbracket_tokens);
            }
            for _ in 0..snap.brace_depth {
                if out.len() >= count {
                    break;
                }
                out.extend_from_slice(&self.rbrace_tokens);
            }
        } else if let CallPhase::Xml { pos, .. } = &snap.phase {
            match pos {
                XmlPos::InKey { .. } => {
                    out.extend_from_slice(&self.arg_key_close_tokens);
                    out.extend_from_slice(&self.arg_value_open_tokens);
                    out.extend_from_slice(&self.arg_value_close_tokens);
                }
                XmlPos::AfterKeyClose => {
                    out.extend_from_slice(&self.arg_value_open_tokens);
                    out.extend_from_slice(&self.arg_value_close_tokens);
                }
                XmlPos::InValue => {
                    out.extend_from_slice(&self.arg_value_close_tokens);
                }
                XmlPos::BetweenArgs | XmlPos::Opaque => {}
            }
        }
        if snap.in_tool_call && out.len() < count {
            out.extend_from_slice(&self.tool_call_close_tokens);
        }
        let pad = self
            .newline_tokens
            .first()
            .or_else(|| self.space_tokens.first())
            .copied()
            .unwrap_or(fallback);
        while out.len() < count {
            out.push(pad);
        }
        out.truncate(count);
        out
    }
}

#[derive(Clone, Debug)]
struct PreTokenizedParam {
    name: String,
    strict_string: bool,
    quoted_tokens: Vec<u32>,
    after_quote_tokens: Vec<u32>,
    first_char_len: usize,
    after_first_char_tokens: Vec<u32>,
    after_key_quote_tokens: Vec<u32>,
    xml_key_tokens: Vec<u32>,
    xml_with_open_tokens: Vec<u32>,
}

impl PreTokenizedParam {
    fn new(name: String, strict_string: bool, vocab: &ToolDraftVocab) -> Self {
        let colon_suffix = if strict_string { ": \"" } else { ": " };
        let quoted = format!("\"{name}\"{colon_suffix}");
        let after_quote = format!("{name}\"{colon_suffix}");
        let first_char_len = name.chars().next().map_or(0, char::len_utf8);
        let after_first_char_tokens = if first_char_len > 0 {
            let rem = &name[first_char_len..];
            vocab.tokenize_str(&format!("{rem}\"{colon_suffix}"))
        } else {
            Vec::new()
        };
        let mut xml_key_tokens = vocab.tokenize_str(&name);
        xml_key_tokens.extend_from_slice(&vocab.arg_key_close_tokens);
        xml_key_tokens.extend_from_slice(&vocab.arg_value_open_tokens);
        let mut xml_with_open_tokens = Vec::with_capacity(1 + xml_key_tokens.len());
        if let Some(ak_open) = vocab.arg_key_open_id {
            xml_with_open_tokens.push(ak_open);
        }
        xml_with_open_tokens.extend_from_slice(&xml_key_tokens);
        Self {
            name,
            strict_string,
            quoted_tokens: vocab.tokenize_str(&quoted),
            after_quote_tokens: vocab.tokenize_str(&after_quote),
            first_char_len,
            after_first_char_tokens,
            after_key_quote_tokens: vocab.tokenize_str(colon_suffix),
            xml_key_tokens,
            xml_with_open_tokens,
        }
    }

    fn suffix_tokens_after_prefix(&self, prefix: &str, vocab: &ToolDraftVocab) -> Vec<u32> {
        if prefix.is_empty() {
            return self.after_quote_tokens.clone();
        }
        if prefix.len() == self.first_char_len {
            return self.after_first_char_tokens.clone();
        }
        if prefix.len() > self.name.len() || !self.name.is_char_boundary(prefix.len()) {
            return Vec::new();
        }
        let colon_suffix = if self.strict_string { ": \"" } else { ": " };
        let rem = &self.name[prefix.len()..];
        vocab.tokenize_str(&format!("{rem}\"{colon_suffix}"))
    }

    fn xml_suffix_after_prefix(&self, prefix: &str, vocab: &ToolDraftVocab) -> Vec<u32> {
        if prefix.is_empty() {
            return self.xml_key_tokens.clone();
        }
        if prefix.len() > self.name.len() || !self.name.is_char_boundary(prefix.len()) {
            return Vec::new();
        }
        let mut out = vocab.tokenize_str(&self.name[prefix.len()..]);
        out.extend_from_slice(&vocab.arg_key_close_tokens);
        out.extend_from_slice(&vocab.arg_value_open_tokens);
        out
    }
}

#[derive(Clone, Debug)]
struct PreTokenizedTool {
    name: String,
    params: Vec<PreTokenizedParam>,
    required_indices: Vec<usize>,
    opening_args_suffix: String,
    header_from_open_tokens: Vec<u32>,
    after_name_tokens: Vec<u32>,
    body_from_brace_tokens: Vec<u32>,
    first_char_len: usize,
    header_after_first_char_tokens: Vec<u32>,
}

impl PreTokenizedTool {
    fn from_tool(tool: &crate::Tool, vocab: &ToolDraftVocab) -> Self {
        let name = tool.function.name.clone();
        let props_map = tool
            .function
            .parameters
            .as_ref()
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object);
        let has_explicit_empty_props = props_map.is_some_and(|m| m.is_empty());

        let mut required_names: Vec<String> = Vec::new();
        if let Some(Value::Array(req_arr)) = tool
            .function
            .parameters
            .as_ref()
            .and_then(|p| p.get("required"))
        {
            for item in req_arr {
                if let Some(s) = item.as_str() {
                    if !required_names.iter().any(|r| r == s)
                        && props_map.is_none_or(|m| m.contains_key(s))
                    {
                        required_names.push(s.to_string());
                    }
                }
            }
        }

        let mut ordered_keys: Vec<String> = required_names.clone();
        if let Some(map) = props_map {
            let mut optional: Vec<&str> = map
                .keys()
                .map(String::as_str)
                .filter(|k| !required_names.iter().any(|r| r == k))
                .collect();
            optional.sort_unstable();
            ordered_keys.extend(optional.into_iter().map(str::to_owned));
        }

        let mut params = Vec::with_capacity(ordered_keys.len());
        let mut required_indices = Vec::with_capacity(required_names.len());
        for (idx, key) in ordered_keys.into_iter().enumerate() {
            if idx < required_names.len() {
                required_indices.push(idx);
            }
            let prop_schema = props_map.and_then(|m| m.get(&key));
            let strict_string = is_strict_string_schema(prop_schema);
            params.push(PreTokenizedParam::new(key, strict_string, vocab));
        }

        let first_idx = if !required_indices.is_empty() {
            Some(required_indices[0])
        } else if params.len() == 1 {
            Some(0)
        } else {
            None
        };

        let opening_args_suffix = if let Some(idx) = first_idx {
            let p = &params[idx];
            let val_quote = if p.strict_string { "\"" } else { "" };
            format!("\n{{\"{}\": {val_quote}", p.name)
        } else if has_explicit_empty_props {
            "\n{}".to_string()
        } else {
            "\n{".to_string()
        };

        let first_char_len = name.chars().next().map_or(0, char::len_utf8);
        let (
            header_from_open_tokens,
            after_name_tokens,
            body_from_brace_tokens,
            header_after_first_char_tokens,
        ) = if let Some(ak_open) = vocab.arg_key_open_id {
            let xml_tail = if let Some(idx) = first_idx {
                params[idx].xml_with_open_tokens.clone()
            } else if has_explicit_empty_props {
                vocab.tool_call_close_tokens.clone()
            } else {
                vec![ak_open]
            };
            let mut from_open = vocab.tokenize_str(&name);
            from_open.extend_from_slice(&xml_tail);
            let after_first = if first_char_len > 0 {
                let mut v = vocab.tokenize_str(&name[first_char_len..]);
                v.extend_from_slice(&xml_tail);
                v
            } else {
                Vec::new()
            };
            (from_open, xml_tail.clone(), xml_tail, after_first)
        } else {
            let from_open = vocab.tokenize_str(&format!("{name}{opening_args_suffix}"));
            let after_name = vocab.tokenize_str(&opening_args_suffix);
            let from_brace = vocab.tokenize_str(&opening_args_suffix[1..]);
            let after_first = if first_char_len > 0 {
                let rem = &name[first_char_len..];
                vocab.tokenize_str(&format!("{rem}{opening_args_suffix}"))
            } else {
                Vec::new()
            };
            (from_open, after_name, from_brace, after_first)
        };

        Self {
            name,
            params,
            required_indices,
            opening_args_suffix,
            header_from_open_tokens,
            after_name_tokens,
            body_from_brace_tokens,
            first_char_len,
            header_after_first_char_tokens,
        }
    }

    fn find_param(&self, key: &str) -> Option<usize> {
        self.params.iter().position(|p| p.name == key)
    }

    fn header_tokens_after_prefix(&self, prefix: &str, vocab: &ToolDraftVocab) -> Vec<u32> {
        if prefix.is_empty() {
            return self.header_from_open_tokens.clone();
        }
        if prefix == self.name {
            return self.after_name_tokens.clone();
        }
        if prefix.len() == self.first_char_len {
            return self.header_after_first_char_tokens.clone();
        }
        if prefix.len() > self.name.len() || !self.name.is_char_boundary(prefix.len()) {
            return Vec::new();
        }
        let rem = &self.name[prefix.len()..];
        if vocab.arg_key_open_id.is_some() {
            let mut out = vocab.tokenize_str(rem);
            out.extend_from_slice(&self.after_name_tokens);
            out
        } else {
            vocab.tokenize_str(&format!("{rem}{}", self.opening_args_suffix))
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PreTokenizedTools {
    tools: Vec<PreTokenizedTool>,
}

impl PreTokenizedTools {
    pub fn new(tools: &[crate::Tool], vocab: &ToolDraftVocab) -> Self {
        Self {
            tools: tools
                .iter()
                .map(|t| PreTokenizedTool::from_tool(t, vocab))
                .collect(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    fn find_tool(&self, name: &str) -> Option<usize> {
        self.tools.iter().position(|t| t.name == name)
    }

    fn unique_prefix_tool(&self, prefix: &str) -> Option<usize> {
        let mut found = None;
        for (idx, tool) in self.tools.iter().enumerate() {
            if tool.name.starts_with(prefix) {
                if found.is_some() {
                    return None;
                }
                found = Some(idx);
            }
        }
        found
    }
}

fn is_strict_string_schema(schema: Option<&Value>) -> bool {
    let Some(schema) = schema else {
        return false;
    };
    if let Some(tp) = schema.get("type") {
        return match tp {
            Value::String(s) => s.eq_ignore_ascii_case("string"),
            Value::Array(items) => {
                !items.is_empty()
                    && items
                        .iter()
                        .all(|v| v.as_str().is_some_and(|s| s.eq_ignore_ascii_case("string")))
            }
            _ => false,
        };
    }
    for comb in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = schema.get(comb) {
            return !branches.is_empty()
                && branches.iter().all(|b| is_strict_string_schema(Some(b)));
        }
    }
    false
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum EnvPos {
    #[default]
    ExpectKey,
    InKey {
        key: String,
    },
    AfterNameKey,
    AwaitNameStr,
    InNameVal {
        val: String,
    },
    AfterArgsKey,
    AwaitArgsObj,
    OtherVal,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum ArgPos {
    #[default]
    AfterOpenBrace,
    AfterComma {
        saw_space: bool,
    },
    InKey {
        prefix: String,
    },
    AfterKey {
        prop_idx: Option<usize>,
        saw_ws: bool,
    },
    InValue,
    Closed,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum XmlPos {
    #[default]
    BetweenArgs,
    InKey {
        prefix: String,
    },
    AfterKeyClose,
    InValue,
    Opaque,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum CallPhase {
    #[default]
    Outside,
    Header {
        prefix: String,
    },
    AwaitBody {
        tool_idx: Option<usize>,
    },
    Json {
        envelope: bool,
        args_brace_depth: usize,
        tool_idx: Option<usize>,
        env_pos: EnvPos,
        arg_pos: ArgPos,
    },
    Xml {
        tool_idx: Option<usize>,
        pos: XmlPos,
    },
}

#[derive(Clone, Debug, Default)]
struct LexerCore {
    in_think: bool,
    in_tool_call: bool,
    brace_depth: usize,
    bracket_depth: usize,
    in_string: bool,
    escaped: bool,
    phase: CallPhase,
    emitted_mask: u64,
    emitted_extra: Vec<usize>,
    tag_tail: Vec<u8>,
}

impl LexerCore {
    fn reset_call(&mut self) {
        self.in_tool_call = false;
        self.brace_depth = 0;
        self.bracket_depth = 0;
        self.in_string = false;
        self.escaped = false;
        self.phase = CallPhase::Outside;
        self.emitted_mask = 0;
        self.emitted_extra.clear();
        self.tag_tail.clear();
    }

    fn enter_tool_call(&mut self) {
        self.in_think = false;
        self.in_tool_call = true;
        self.brace_depth = 0;
        self.bracket_depth = 0;
        self.in_string = false;
        self.escaped = false;
        self.phase = CallPhase::Header {
            prefix: String::new(),
        };
        self.emitted_mask = 0;
        self.emitted_extra.clear();
        self.tag_tail.clear();
    }

    #[inline]
    fn in_json_mode(&self) -> bool {
        matches!(self.phase, CallPhase::Json { .. })
    }

    #[inline]
    fn is_open_context(&self) -> bool {
        self.in_tool_call || self.in_string || self.brace_depth > 0 || self.bracket_depth > 0
    }

    fn mark_emitted(&mut self, idx: usize) {
        if idx < BITMASK_CAP {
            self.emitted_mask |= 1u64 << idx;
        } else if !self.emitted_extra.contains(&idx) {
            self.emitted_extra.push(idx);
        }
    }

    fn is_emitted(&self, idx: usize) -> bool {
        if idx < BITMASK_CAP {
            (self.emitted_mask & (1u64 << idx)) != 0
        } else {
            self.emitted_extra.contains(&idx)
        }
    }

    fn push_tag_byte(&mut self, b: u8) {
        if self.tag_tail.len() == TAG_TAIL_CAP {
            self.tag_tail.remove(0);
        }
        self.tag_tail.push(b);
    }

    fn tail_ends_with(&self, needle: &[u8]) -> bool {
        self.tag_tail.len() >= needle.len()
            && &self.tag_tail[self.tag_tail.len() - needle.len()..] == needle
    }

    fn step_token(&mut self, tok: u32, vocab: &ToolDraftVocab, schema: Option<&PreTokenizedTools>) {
        match vocab.special_kind(tok) {
            SpecialTokKind::ToolCallOpen => {
                self.enter_tool_call();
                return;
            }
            SpecialTokKind::ToolCallClose => {
                self.reset_call();
                return;
            }
            SpecialTokKind::ThinkOpen => {
                self.reset_call();
                self.in_think = true;
                return;
            }
            SpecialTokKind::ThinkClose => {
                self.in_think = false;
                self.tag_tail.clear();
                return;
            }
            SpecialTokKind::ArgKeyOpen => {
                if self.in_tool_call && !self.in_json_mode() {
                    let tool_idx = self.resolve_xml_tool_idx(schema);
                    self.phase = CallPhase::Xml {
                        tool_idx,
                        pos: XmlPos::InKey {
                            prefix: String::new(),
                        },
                    };
                }
                return;
            }
            SpecialTokKind::ArgKeyClose => {
                if self.in_tool_call && !self.in_json_mode() {
                    let mut mark_idx = None;
                    let tool_idx = match &self.phase {
                        CallPhase::Xml { tool_idx, pos } => {
                            if let (Some(t_idx), XmlPos::InKey { prefix }) = (*tool_idx, pos) {
                                mark_idx = schema
                                    .and_then(|s| s.tools.get(t_idx))
                                    .and_then(|t| t.find_param(prefix.trim()));
                            }
                            *tool_idx
                        }
                        _ => self.resolve_xml_tool_idx(schema),
                    };
                    if let Some(idx) = mark_idx {
                        self.mark_emitted(idx);
                    }
                    self.phase = CallPhase::Xml {
                        tool_idx,
                        pos: XmlPos::AfterKeyClose,
                    };
                }
                return;
            }
            SpecialTokKind::ArgValueOpen => {
                if self.in_tool_call && !self.in_json_mode() {
                    let tool_idx = self.resolve_xml_tool_idx(schema);
                    self.phase = CallPhase::Xml {
                        tool_idx,
                        pos: XmlPos::InValue,
                    };
                }
                return;
            }
            SpecialTokKind::ArgValueClose => {
                if self.in_tool_call && !self.in_json_mode() {
                    let tool_idx = self.resolve_xml_tool_idx(schema);
                    self.phase = CallPhase::Xml {
                        tool_idx,
                        pos: XmlPos::BetweenArgs,
                    };
                }
                return;
            }
            SpecialTokKind::PrematureTurnEnd => {
                self.reset_call();
                self.in_think = false;
                return;
            }
            SpecialTokKind::Normal => {}
        }

        for &b in vocab.normal_bytes(tok) {
            self.step_byte(b, schema);
        }
    }

    fn resolve_xml_tool_idx(&self, schema: Option<&PreTokenizedTools>) -> Option<usize> {
        match &self.phase {
            CallPhase::Header { prefix } => schema.and_then(|s| s.find_tool(prefix.trim())),
            CallPhase::AwaitBody { tool_idx } | CallPhase::Xml { tool_idx, .. } => *tool_idx,
            _ => None,
        }
    }

    fn step_byte(&mut self, b: u8, schema: Option<&PreTokenizedTools>) {
        self.push_tag_byte(b);

        if self.in_think {
            if self.tail_ends_with(THINK_CLOSE_TAG.as_bytes()) {
                self.in_think = false;
                self.tag_tail.clear();
            } else if self.tail_ends_with(QWEN_TOOL_CALL_OPEN.as_bytes()) {
                self.enter_tool_call();
            }
            return;
        }

        if !self.in_tool_call && !self.in_json_mode() {
            if self.tail_ends_with(THINK_OPEN_TAG.as_bytes()) {
                self.in_think = true;
                self.tag_tail.clear();
                return;
            }
            if self.tail_ends_with(QWEN_TOOL_CALL_OPEN.as_bytes()) {
                self.enter_tool_call();
                return;
            }
            if b == b'{' && schema.is_some_and(|s| !s.is_empty()) {
                self.brace_depth = 1;
                self.bracket_depth = 0;
                self.in_string = false;
                self.escaped = false;
                self.emitted_mask = 0;
                self.emitted_extra.clear();
                self.phase = CallPhase::Json {
                    envelope: true,
                    args_brace_depth: 2,
                    tool_idx: None,
                    env_pos: EnvPos::ExpectKey,
                    arg_pos: ArgPos::AfterOpenBrace,
                };
            }
            return;
        }

        if self.in_tool_call
            && (!self.in_json_mode() || !self.in_string)
            && self.tail_ends_with(QWEN_TOOL_CALL_CLOSE.as_bytes())
        {
            self.reset_call();
            return;
        }

        match &mut self.phase {
            CallPhase::Outside => {}
            CallPhase::Xml { pos, .. } => {
                if let XmlPos::InKey { prefix } = pos {
                    if b.is_ascii() && !b.is_ascii_control() {
                        prefix.push(b as char);
                    }
                }
            }
            CallPhase::Header { prefix } => {
                if prefix.is_empty() && b.is_ascii_whitespace() {
                    return;
                }
                if b == b'{' {
                    self.brace_depth = 1;
                    self.bracket_depth = 0;
                    self.in_string = false;
                    self.escaped = false;
                    if prefix.is_empty() {
                        self.phase = CallPhase::Json {
                            envelope: true,
                            args_brace_depth: 2,
                            tool_idx: None,
                            env_pos: EnvPos::ExpectKey,
                            arg_pos: ArgPos::AfterOpenBrace,
                        };
                    } else {
                        let tool_idx = schema.and_then(|s| s.find_tool(prefix.trim()));
                        self.phase = CallPhase::Json {
                            envelope: false,
                            args_brace_depth: 1,
                            tool_idx,
                            env_pos: EnvPos::OtherVal,
                            arg_pos: ArgPos::AfterOpenBrace,
                        };
                    }
                    return;
                }
                if b == b'\n' || b == b'\r' {
                    let tool_idx = schema.and_then(|s| s.find_tool(prefix.trim()));
                    self.phase = CallPhase::AwaitBody { tool_idx };
                    return;
                }
                if b == b'<' {
                    let tool_idx = schema.and_then(|s| s.find_tool(prefix.trim()));
                    self.phase = CallPhase::Xml {
                        tool_idx,
                        pos: XmlPos::Opaque,
                    };
                    return;
                }
                if b.is_ascii() && !b.is_ascii_control() {
                    prefix.push(b as char);
                    if prefix.starts_with(FUNCTION_OPEN) || prefix.ends_with(GLM_ARG_KEY_OPEN) {
                        self.phase = CallPhase::Xml {
                            tool_idx: None,
                            pos: XmlPos::Opaque,
                        };
                    }
                }
            }
            CallPhase::AwaitBody { tool_idx } => {
                let saved_idx = *tool_idx;
                if b.is_ascii_whitespace() {
                    return;
                }
                if b == b'{' {
                    self.brace_depth = 1;
                    self.bracket_depth = 0;
                    self.in_string = false;
                    self.escaped = false;
                    self.phase = CallPhase::Json {
                        envelope: false,
                        args_brace_depth: 1,
                        tool_idx: saved_idx,
                        env_pos: EnvPos::OtherVal,
                        arg_pos: ArgPos::AfterOpenBrace,
                    };
                } else if b == b'<' {
                    self.phase = CallPhase::Xml {
                        tool_idx: saved_idx,
                        pos: XmlPos::Opaque,
                    };
                }
            }
            CallPhase::Json { .. } => {
                self.step_json_byte(b, schema);
            }
        }
    }

    fn step_json_byte(&mut self, b: u8, schema: Option<&PreTokenizedTools>) {
        if self.in_string {
            if self.escaped {
                self.escaped = false;
                if let CallPhase::Json {
                    envelope,
                    args_brace_depth,
                    env_pos,
                    arg_pos,
                    ..
                } = &mut self.phase
                {
                    if *envelope && self.brace_depth == 1 && self.bracket_depth == 0 {
                        match env_pos {
                            EnvPos::InKey { key } => key.push(b as char),
                            EnvPos::InNameVal { val } => val.push(b as char),
                            _ => {}
                        }
                    } else if self.brace_depth == *args_brace_depth && self.bracket_depth == 0 {
                        if let ArgPos::InKey { prefix } = arg_pos {
                            prefix.push(b as char);
                        }
                    }
                }
                return;
            }
            if b == b'\\' {
                self.escaped = true;
                return;
            }
            if b == b'"' {
                self.in_string = false;
                self.finish_json_string(schema);
                return;
            }
            self.append_json_string_byte(b, schema);
            return;
        }

        if b == b'"' {
            self.in_string = true;
            self.escaped = false;
            if let CallPhase::Json {
                envelope,
                args_brace_depth,
                env_pos,
                arg_pos,
                ..
            } = &mut self.phase
            {
                if *envelope && self.brace_depth == 1 && self.bracket_depth == 0 {
                    match env_pos {
                        EnvPos::ExpectKey => {
                            *env_pos = EnvPos::InKey { key: String::new() };
                        }
                        EnvPos::AwaitNameStr => {
                            *env_pos = EnvPos::InNameVal { val: String::new() };
                        }
                        _ => *env_pos = EnvPos::OtherVal,
                    }
                } else if self.brace_depth == *args_brace_depth && self.bracket_depth == 0 {
                    if matches!(arg_pos, ArgPos::AfterOpenBrace | ArgPos::AfterComma { .. }) {
                        *arg_pos = ArgPos::InKey {
                            prefix: String::new(),
                        };
                    }
                }
            }
            return;
        }

        if b == b'[' {
            self.bracket_depth += 1;
            return;
        }
        if b == b']' {
            self.bracket_depth = self.bracket_depth.saturating_sub(1);
            return;
        }
        if b == b'{' {
            self.brace_depth += 1;
            if let CallPhase::Json {
                envelope,
                args_brace_depth,
                env_pos,
                arg_pos,
                ..
            } = &mut self.phase
            {
                if *envelope
                    && self.brace_depth == 2
                    && self.bracket_depth == 0
                    && *env_pos == EnvPos::AwaitArgsObj
                {
                    *args_brace_depth = 2;
                    *arg_pos = ArgPos::AfterOpenBrace;
                }
            }
            return;
        }
        if b == b'}' {
            let prev_depth = self.brace_depth;
            self.brace_depth = self.brace_depth.saturating_sub(1);
            if let CallPhase::Json {
                args_brace_depth,
                arg_pos,
                ..
            } = &mut self.phase
            {
                if prev_depth == *args_brace_depth && self.bracket_depth == 0 {
                    *arg_pos = ArgPos::Closed;
                }
            }
            if self.brace_depth == 0 && !self.in_tool_call {
                self.reset_call();
            }
            return;
        }

        if let CallPhase::Json {
            envelope,
            args_brace_depth,
            env_pos,
            arg_pos,
            ..
        } = &mut self.phase
        {
            if *envelope && self.brace_depth == 1 && self.bracket_depth == 0 {
                match env_pos {
                    EnvPos::AfterNameKey if b == b':' => *env_pos = EnvPos::AwaitNameStr,
                    EnvPos::AfterArgsKey if b == b':' => *env_pos = EnvPos::AwaitArgsObj,
                    _ if b == b',' => *env_pos = EnvPos::ExpectKey,
                    _ => {}
                }
                return;
            }
            if self.brace_depth == *args_brace_depth && self.bracket_depth == 0 {
                match arg_pos {
                    ArgPos::AfterComma { saw_space } if b.is_ascii_whitespace() => {
                        *saw_space = true;
                    }
                    ArgPos::AfterKey { saw_ws, .. } => {
                        if b == b':' {
                            *arg_pos = ArgPos::InValue;
                        } else if b.is_ascii_whitespace() {
                            *saw_ws = true;
                        }
                    }
                    ArgPos::InValue if b == b',' => {
                        *arg_pos = ArgPos::AfterComma { saw_space: false };
                    }
                    _ => {}
                }
            }
        }
    }

    fn append_json_string_byte(&mut self, b: u8, schema: Option<&PreTokenizedTools>) {
        if !b.is_ascii() {
            return;
        }
        let ch = b as char;
        let mut promote_direct = None;
        if let CallPhase::Json {
            envelope,
            args_brace_depth,
            tool_idx,
            env_pos,
            arg_pos,
        } = &mut self.phase
        {
            if *envelope && self.brace_depth == 1 && self.bracket_depth == 0 {
                match env_pos {
                    EnvPos::InKey { key } => {
                        key.push(ch);
                        // Single-tool direct JSON `{"rack_id": ...}` without outer `name`/`arguments` wrapper.
                        if tool_idx.is_none()
                            && !"name".starts_with(key.as_str())
                            && !"arguments".starts_with(key.as_str())
                        {
                            if let Some(s) = schema.filter(|s| s.tools.len() == 1) {
                                if s.tools[0]
                                    .params
                                    .iter()
                                    .any(|p| p.name.starts_with(key.as_str()))
                                {
                                    promote_direct = Some(key.clone());
                                }
                            }
                        }
                    }
                    EnvPos::InNameVal { val } => val.push(ch),
                    _ => {}
                }
            } else if self.brace_depth == *args_brace_depth && self.bracket_depth == 0 {
                if let ArgPos::InKey { prefix } = arg_pos {
                    prefix.push(ch);
                }
            }
        }

        if let Some(prefix) = promote_direct {
            self.phase = CallPhase::Json {
                envelope: false,
                args_brace_depth: 1,
                tool_idx: Some(0),
                env_pos: EnvPos::OtherVal,
                arg_pos: ArgPos::InKey { prefix },
            };
        }
    }

    fn finish_json_string(&mut self, schema: Option<&PreTokenizedTools>) {
        let mut mark_idx = None;
        if let CallPhase::Json {
            envelope,
            args_brace_depth,
            tool_idx,
            env_pos,
            arg_pos,
        } = &mut self.phase
        {
            if *envelope && self.brace_depth == 1 && self.bracket_depth == 0 {
                match env_pos {
                    EnvPos::InKey { key } => {
                        if key == "name" {
                            *env_pos = EnvPos::AfterNameKey;
                        } else if key == "arguments" {
                            *env_pos = EnvPos::AfterArgsKey;
                        } else {
                            *env_pos = EnvPos::OtherVal;
                        }
                    }
                    EnvPos::InNameVal { val } => {
                        *tool_idx = schema.and_then(|s| s.find_tool(val));
                        *env_pos = EnvPos::OtherVal;
                    }
                    _ => {}
                }
            } else if self.brace_depth == *args_brace_depth && self.bracket_depth == 0 {
                if let ArgPos::InKey { prefix } = arg_pos {
                    let prop_idx = tool_idx
                        .and_then(|t| schema.and_then(|s| s.tools.get(t)))
                        .and_then(|tool| tool.find_param(prefix));
                    mark_idx = prop_idx;
                    *arg_pos = ArgPos::AfterKey {
                        prop_idx,
                        saw_ws: false,
                    };
                }
            }
        }
        if let Some(idx) = mark_idx {
            self.mark_emitted(idx);
        }
    }

    fn is_illegal_draft_token(
        &self,
        tok: u32,
        vocab: &ToolDraftVocab,
        stop_tokens: &[u32],
    ) -> bool {
        if stop_tokens.contains(&tok) {
            return true;
        }
        match vocab.special_kind(tok) {
            SpecialTokKind::PrematureTurnEnd
            | SpecialTokKind::ThinkOpen
            | SpecialTokKind::ThinkClose => {
                return true;
            }
            SpecialTokKind::ToolCallOpen => return self.in_tool_call,
            SpecialTokKind::ToolCallClose => {
                if self.in_json_mode() {
                    return self.in_string || self.brace_depth > 0 || self.bracket_depth > 0;
                }
                if let CallPhase::Xml { pos, .. } = &self.phase {
                    return matches!(
                        pos,
                        XmlPos::InKey { .. } | XmlPos::AfterKeyClose | XmlPos::InValue
                    );
                }
                return false;
            }
            SpecialTokKind::ArgKeyOpen
            | SpecialTokKind::ArgKeyClose
            | SpecialTokKind::ArgValueOpen
            | SpecialTokKind::ArgValueClose => return self.in_json_mode(),
            SpecialTokKind::Normal => {}
        }

        let bytes = vocab.normal_bytes(tok);
        let mut trial = self.clone();
        for &b in bytes {
            if !trial.is_open_context() {
                trial.step_byte(b, None);
                continue;
            }
            if trial.in_json_mode() && trial.in_string {
                if b < CONTROL_SPACE_MIN {
                    return true;
                }
            } else if b < CONTROL_SPACE_MIN && !matches!(b, b'\t' | b'\n' | b'\r') {
                return true;
            }
            let was_open_json = trial.in_json_mode() && (trial.in_string || trial.brace_depth > 0);
            trial.step_byte(b, None);
            if was_open_json && !trial.in_tool_call && self.in_tool_call {
                // Raw `</tool_call>` text closed the block while JSON string or braces were still open.
                return true;
            }
            for tag in PREMATURE_TURN_TAGS {
                if trial.tail_ends_with(tag.as_bytes()) {
                    return true;
                }
            }
        }
        false
    }
}

#[derive(Clone, Debug, Default)]
pub struct ToolJsonState {
    vocab: Option<Arc<ToolDraftVocab>>,
    schema: Option<Arc<PreTokenizedTools>>,
    core: LexerCore,
    cursor: usize,
}

impl ToolJsonState {
    pub fn init_prompt(
        &mut self,
        vocab: Option<Arc<ToolDraftVocab>>,
        schema: Option<Arc<PreTokenizedTools>>,
        prompt_tokens: &[u32],
    ) {
        let in_think = vocab
            .as_deref()
            .is_some_and(|v| v.prompt_ends_in_think(prompt_tokens));
        self.vocab = vocab;
        self.schema = schema;
        self.core = LexerCore {
            in_think,
            ..LexerCore::default()
        };
        self.cursor = prompt_tokens.len();
    }

    pub fn is_active(&self) -> bool {
        self.vocab.is_some()
    }

    #[cfg(test)]
    pub fn in_tool_call(&self) -> bool {
        self.core.in_tool_call
    }

    #[cfg(test)]
    pub fn brace_depth(&self) -> usize {
        self.core.brace_depth
    }

    #[cfg(test)]
    pub fn in_string(&self) -> bool {
        self.core.in_string
    }

    #[cfg(test)]
    pub fn escaped(&self) -> bool {
        self.core.escaped
    }

    #[cfg(test)]
    pub fn expecting_key(&self) -> bool {
        match &self.core.phase {
            CallPhase::Json {
                args_brace_depth,
                arg_pos,
                ..
            } if self.core.brace_depth == *args_brace_depth && self.core.bracket_depth == 0 => {
                matches!(
                    arg_pos,
                    ArgPos::AfterOpenBrace | ArgPos::AfterComma { .. } | ArgPos::InKey { .. }
                )
            }
            _ => false,
        }
    }

    #[cfg(test)]
    pub fn active_tool_name(&self) -> Option<&str> {
        let schema = self.schema.as_deref()?;
        let idx = match &self.core.phase {
            CallPhase::AwaitBody { tool_idx }
            | CallPhase::Json { tool_idx, .. }
            | CallPhase::Xml { tool_idx, .. } => (*tool_idx)?,
            CallPhase::Header { prefix } => schema.find_tool(prefix.trim())?,
            CallPhase::Outside => return None,
        };
        schema.tools.get(idx).map(|t| t.name.as_str())
    }

    pub fn observe_emitted(&mut self, token: u32) {
        self.cursor += 1;
        let Some(vocab) = self.vocab.as_deref() else {
            return;
        };
        self.core.step_token(token, vocab, self.schema.as_deref());
    }

    pub fn catch_up_committed(&mut self, committed_tokens: &[u32]) {
        let Some(vocab) = self.vocab.as_deref() else {
            return;
        };
        if self.cursor >= committed_tokens.len() {
            return;
        }
        let schema = self.schema.as_deref();
        for &tok in &committed_tokens[self.cursor..] {
            self.cursor += 1;
            self.core.step_token(tok, vocab, schema);
        }
    }

    pub fn catch_up_with_current(&mut self, committed_tokens: &[u32], current_token: u32) {
        if self.vocab.is_none() {
            return;
        }
        self.catch_up_committed(committed_tokens);
        if self.cursor == committed_tokens.len() {
            self.observe_emitted(current_token);
        }
    }

    fn next_unemitted_key(&self, tool: &PreTokenizedTool) -> Option<usize> {
        for &req_idx in &tool.required_indices {
            if !self.core.is_emitted(req_idx) {
                return Some(req_idx);
            }
        }
        let mut sole = None;
        for idx in 0..tool.params.len() {
            if !self.core.is_emitted(idx) {
                if sole.is_some() {
                    return None;
                }
                sole = Some(idx);
            }
        }
        sole
    }

    fn unique_prefix_key(&self, tool: &PreTokenizedTool, prefix: &str) -> Option<usize> {
        let mut found = None;
        for (idx, param) in tool.params.iter().enumerate() {
            if !self.core.is_emitted(idx) && param.name.starts_with(prefix) {
                if found.is_some() {
                    return None;
                }
                found = Some(idx);
            }
        }
        found
    }

    pub fn propose_deterministic_drafts(&self, max_k: usize) -> Option<Vec<u32>> {
        if max_k == 0 {
            return None;
        }
        let vocab = self.vocab.as_deref()?;
        let schema = self.schema.as_deref().filter(|s| !s.is_empty())?;

        let slice_up_to = |tokens: &[u32]| -> Option<Vec<u32>> {
            (!tokens.is_empty()).then(|| tokens[..tokens.len().min(max_k)].to_vec())
        };

        match &self.core.phase {
            CallPhase::Outside => None,
            CallPhase::Xml { tool_idx, pos } => {
                let tool = schema.tools.get((*tool_idx)?)?;
                match pos {
                    XmlPos::BetweenArgs => {
                        let req_idx = tool
                            .required_indices
                            .iter()
                            .copied()
                            .find(|&idx| !self.core.is_emitted(idx))?;
                        slice_up_to(&tool.params[req_idx].xml_with_open_tokens)
                    }
                    XmlPos::InKey { prefix } => {
                        if prefix.is_empty() {
                            let p_idx = self.next_unemitted_key(tool)?;
                            slice_up_to(&tool.params[p_idx].xml_key_tokens)
                        } else {
                            let p_idx = self.unique_prefix_key(tool, prefix)?;
                            let toks = tool.params[p_idx].xml_suffix_after_prefix(prefix, vocab);
                            slice_up_to(&toks)
                        }
                    }
                    XmlPos::AfterKeyClose => slice_up_to(&vocab.arg_value_open_tokens),
                    XmlPos::InValue | XmlPos::Opaque => None,
                }
            }
            CallPhase::Header { prefix } => {
                let tool_idx = if prefix.is_empty() {
                    (schema.tools.len() == 1).then_some(0)?
                } else {
                    schema.unique_prefix_tool(prefix)?
                };
                let toks = schema.tools[tool_idx].header_tokens_after_prefix(prefix, vocab);
                slice_up_to(&toks)
            }
            CallPhase::AwaitBody {
                tool_idx: Some(t_idx),
            } => slice_up_to(&schema.tools[*t_idx].body_from_brace_tokens),
            CallPhase::AwaitBody { tool_idx: None } => None,
            CallPhase::Json {
                envelope,
                args_brace_depth,
                tool_idx,
                env_pos,
                arg_pos,
            } => {
                if *envelope && self.core.brace_depth == 1 && self.core.bracket_depth == 0 {
                    if let EnvPos::InNameVal { val } = env_pos {
                        if !self.core.escaped {
                            let matched = if val.is_empty() {
                                (schema.tools.len() == 1).then_some(0)
                            } else {
                                schema.unique_prefix_tool(val)
                            };
                            if let Some(idx) = matched {
                                let name = &schema.tools[idx].name;
                                if val.len() <= name.len() && name.is_char_boundary(val.len()) {
                                    let rem = &name[val.len()..];
                                    let toks =
                                        vocab.tokenize_str(&format!("{rem}\", \"arguments\": {{"));
                                    return slice_up_to(&toks);
                                }
                            }
                        }
                    }
                    // Single-tool direct `<tool_call>{"` before the first key character disambiguates envelope vs direct.
                    return None;
                }

                if self.core.brace_depth != *args_brace_depth || self.core.bracket_depth != 0 {
                    return None;
                }
                let tool = schema.tools.get((*tool_idx)?)?;
                match arg_pos {
                    ArgPos::AfterOpenBrace | ArgPos::AfterComma { saw_space: true } => {
                        let p_idx = self.next_unemitted_key(tool)?;
                        slice_up_to(&tool.params[p_idx].quoted_tokens)
                    }
                    ArgPos::InKey { prefix } if !self.core.escaped => {
                        if prefix.is_empty() {
                            let p_idx = self.next_unemitted_key(tool)?;
                            slice_up_to(&tool.params[p_idx].after_quote_tokens)
                        } else {
                            let p_idx = self.unique_prefix_key(tool, prefix)?;
                            let toks = tool.params[p_idx].suffix_tokens_after_prefix(prefix, vocab);
                            slice_up_to(&toks)
                        }
                    }
                    ArgPos::AfterKey {
                        prop_idx: Some(p_idx),
                        saw_ws: false,
                    } => slice_up_to(&tool.params[*p_idx].after_key_quote_tokens),
                    _ => None,
                }
            }
        }
    }

    pub fn sanitize_draft_tokens(
        &self,
        drafts: &mut Vec<u32>,
        stop_tokens: &[u32],
    ) -> Option<usize> {
        if drafts.len() <= 1 {
            return None;
        }
        let vocab = self.vocab.as_deref()?;
        let schema = self.schema.as_deref();
        let mut trial = self.core.clone();

        for idx in 0..drafts.len() {
            let tok = drafts[idx];
            if idx > 0
                && trial.is_open_context()
                && trial.is_illegal_draft_token(tok, vocab, stop_tokens)
            {
                let fill = vocab.closing_fill_for(&trial, drafts.len() - idx, drafts[idx - 1]);
                if fill.is_empty() {
                    drafts.truncate(idx);
                } else {
                    drafts[idx..].copy_from_slice(&fill);
                }
                return Some(idx);
            }
            trial.step_token(tok, vocab, schema);
        }
        None
    }

    pub fn boost_drafts(&self, drafts: &mut Vec<u32>, max_k: usize, stop_tokens: &[u32]) {
        if !self.is_active() || max_k == 0 {
            return;
        }
        if let Some(det) = self.propose_deterministic_drafts(max_k) {
            if drafts.len() < det.len() {
                drafts.resize(det.len(), 0);
            }
            drafts[..det.len()].copy_from_slice(&det);
        }
        let _ = self.sanitize_draft_tokens(drafts, stop_tokens);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use llguidance::toktrie::{TokRxInfo, TokenizerEnv};
    use mistralrs_mcp::{Function, Tool, ToolType};
    use serde_json::json;

    use super::*;

    struct TestTokEnv {
        trie: TokTrie,
    }

    impl TokenizerEnv for TestTokEnv {
        fn tok_trie(&self) -> &TokTrie {
            &self.trie
        }

        fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<u32> {
            self.trie.greedy_tokenize(bytes)
        }

        fn tokenize_is_canonical(&self) -> bool {
            false
        }
    }

    struct TestVocabIds {
        eos: u32,
        tool_open: u32,
        tool_close: u32,
        observation: u32,
        user: u32,
        think_open: u32,
        think_close: u32,
    }

    fn build_test_vocab() -> (Arc<ToolDraftVocab>, TestVocabIds) {
        let mut tokens: Vec<Vec<u8>> = (0_u8..=127).map(|b| vec![b]).collect();
        // Realistic multi-byte BPE merges used by GLM/Qwen tokenizers on JSON tool calls.
        for merged in [
            "{\"", "\":", " \"", ": ", ", ", ",\"", "\n{", "rack", "_id", "zone", "verbose",
            "filter", "get_", "power", "status", "set_", "fan",
        ] {
            tokens.push(merged.as_bytes().to_vec());
        }
        let push_special = |tokens: &mut Vec<Vec<u8>>, name: &str| -> u32 {
            let id = tokens.len() as u32;
            let mut raw = vec![TokTrie::SPECIAL_TOKEN_MARKER];
            raw.extend_from_slice(name.as_bytes());
            tokens.push(raw);
            id
        };
        let eos = push_special(&mut tokens, "<|endoftext|>");
        let tool_open = push_special(&mut tokens, "<tool_call>");
        let tool_close = push_special(&mut tokens, "</tool_call>");
        let observation = push_special(&mut tokens, "<|observation|>");
        let user = push_special(&mut tokens, "<|user|>");
        let think_open = push_special(&mut tokens, "<think>");
        let think_close = push_special(&mut tokens, "</think>");

        let trie = TokTrie::from(&TokRxInfo::new(tokens.len() as u32, eos), &tokens);
        let env: TokEnv = Arc::new(TestTokEnv { trie });
        let vocab = Arc::new(ToolDraftVocab::from_tok_env(env, &[eos]));
        (
            vocab,
            TestVocabIds {
                eos,
                tool_open,
                tool_close,
                observation,
                user,
                think_open,
                think_close,
            },
        )
    }

    fn decode_tokens(vocab: &ToolDraftVocab, toks: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &t in toks {
            bytes.extend_from_slice(vocab.normal_bytes(t));
        }
        String::from_utf8(bytes).expect("valid utf8")
    }

    fn feed_text(state: &mut ToolJsonState, vocab: &ToolDraftVocab, text: &str) {
        for tok in vocab.tokenize_str(text) {
            state.observe_emitted(tok);
        }
    }

    fn make_tool(name: &str, schema: Value) -> Tool {
        let params: HashMap<String, Value> = serde_json::from_value(schema).unwrap();
        Tool {
            tp: ToolType::Function,
            function: Function {
                description: None,
                name: name.to_string(),
                parameters: Some(params),
                strict: None,
            },
        }
    }

    #[test]
    fn single_tool_header_and_schema_key_proposals_never_repeat_emitted_keys() {
        let (vocab, ids) = build_test_vocab();
        let tool = make_tool(
            "get_rack_power",
            json!({
                "type": "object",
                "properties": {
                    "rack_id": { "type": "string" },
                    "zone": { "type": "string" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["rack_id", "verbose"]
            }),
        );
        let schema = Arc::new(PreTokenizedTools::new(&[tool], &vocab));
        let mut state = ToolJsonState::default();
        assert!(!state.is_active());
        state.init_prompt(Some(vocab.clone()), Some(schema), &[]);
        assert!(state.is_active());

        state.observe_emitted(ids.tool_open);
        assert!(state.in_tool_call());

        // Right after `<tool_call>` with 1 declared tool: proposes `get_rack_power\n{"rack_id": "`.
        let header_drafts = state.propose_deterministic_drafts(16).unwrap();
        assert_eq!(
            decode_tokens(&vocab, &header_drafts),
            "get_rack_power\n{\"rack_id\": \""
        );

        // Advance to `{"` inside `get_rack_power` arguments: proposes exact `"rack_id": "` suffix after `{"`.
        feed_text(&mut state, &vocab, "get_rack_power\n{\"");
        assert_eq!(state.active_tool_name(), Some("get_rack_power"));
        assert_eq!(state.brace_depth(), 1);
        assert!(state.in_string());
        assert!(state.expecting_key());
        let after_open_quote = state.propose_deterministic_drafts(7).unwrap();
        assert_eq!(decode_tokens(&vocab, &after_open_quote), "rack_id\": \"");
        let full_key_span = vocab.tokenize_str("rack_id\": \"");
        assert_eq!(
            after_open_quote.as_slice(),
            &full_key_span[..after_open_quote.len()]
        );

        // Emit `rack_id": "R-42", ` and verify `"rack_id"` is NEVER re-proposed; next required key `"verbose": ` is proposed!
        feed_text(&mut state, &vocab, "rack_id\": \"R-42\", ");
        assert!(!state.in_string());
        assert!(state.expecting_key());
        let second_req = state.propose_deterministic_drafts(7).unwrap();
        assert_eq!(decode_tokens(&vocab, &second_req), "\"verbose\": ");

        // Emit `"verbose": true,"`: both required keys are emitted, leaving `"zone"` as the sole unemitted schema key!
        feed_text(&mut state, &vocab, "\"verbose\": true,\"");
        let third_key = state.propose_deterministic_drafts(7).unwrap();
        assert_eq!(decode_tokens(&vocab, &third_key), "zone\": \"");

        // Once all 3 keys are emitted, no key is ever re-proposed.
        feed_text(&mut state, &vocab, "zone\": \"us-east\", ");
        assert_eq!(state.propose_deterministic_drafts(7), None);

        feed_text(&mut state, &vocab, "}");
        state.observe_emitted(ids.tool_close);
        assert!(!state.in_tool_call());
        assert_eq!(state.brace_depth(), 0);
    }

    #[test]
    fn multi_tool_prefix_disambiguation_and_partial_key_prefix_proposals() {
        let (vocab, ids) = build_test_vocab();
        let tools = vec![
            make_tool(
                "set_fan_speed",
                json!({
                    "type": "object",
                    "properties": {
                        "rack_id": { "type": "string" },
                        "rpm": { "type": "integer" },
                        "reason": { "type": "string" }
                    },
                    "required": []
                }),
            ),
            make_tool(
                "set_power_cap",
                json!({
                    "type": "object",
                    "properties": { "watts": { "type": "number" } },
                    "required": ["watts"]
                }),
            ),
            make_tool(
                "get_rack_status",
                json!({
                    "type": "object",
                    "properties": { "rack_id": { "type": "string" } },
                    "required": ["rack_id"]
                }),
            ),
        ];
        let schema = Arc::new(PreTokenizedTools::new(&tools, &vocab));
        let mut state = ToolJsonState::default();
        assert!(!state.is_active());
        state.init_prompt(Some(vocab.clone()), Some(schema), &[]);
        assert!(state.is_active());

        state.observe_emitted(ids.tool_open);
        // 3 tools declared: ambiguous right after `<tool_call>`.
        assert_eq!(state.propose_deterministic_drafts(7), None);

        // Prefix `"set_"` is still shared by `set_fan_speed` and `set_power_cap`.
        feed_text(&mut state, &vocab, "set_");
        assert_eq!(state.propose_deterministic_drafts(7), None);

        // Adding `'f'` uniquely selects `set_fan_speed`!
        feed_text(&mut state, &vocab, "f");
        let header_rem = state.propose_deterministic_drafts(16).unwrap();
        assert_eq!(decode_tokens(&vocab, &header_rem), "an_speed\n{");

        // Enter `{`: `set_fan_speed` has 0 required keys and 3 optional keys (`rack_id`, `reason`, `rpm`).
        feed_text(&mut state, &vocab, "an_speed\n{\"");
        assert_eq!(state.propose_deterministic_drafts(7), None);

        // `"r` is still shared by `rack_id`, `reason`, `rpm`.
        feed_text(&mut state, &vocab, "r");
        assert_eq!(state.propose_deterministic_drafts(7), None);

        // `"ra` uniquely selects `rack_id` (string -> trailing `"`)!
        feed_text(&mut state, &vocab, "a");
        let rack_rem = state.propose_deterministic_drafts(7).unwrap();
        assert_eq!(decode_tokens(&vocab, &rack_rem), "ck_id\": \"");

        // Finish `rack_id` and test `"rp` -> uniquely selects integer `rpm` (non-string -> no trailing `"`).
        feed_text(&mut state, &vocab, "ck_id\": \"R-9\", \"rp");
        let rpm_rem = state.propose_deterministic_drafts(7).unwrap();
        assert_eq!(decode_tokens(&vocab, &rpm_rem), "m\": ");
    }

    #[test]
    fn nested_objects_arrays_and_escaped_quotes_preserve_top_level_key_tracking() {
        let (vocab, ids) = build_test_vocab();
        let tool = make_tool(
            "query_racks",
            json!({
                "type": "object",
                "properties": {
                    "note": { "type": "string" },
                    "filter": { "type": "object" },
                    "rack_id": { "type": "string" }
                },
                "required": ["note", "filter", "rack_id"]
            }),
        );
        let schema = Arc::new(PreTokenizedTools::new(&[tool], &vocab));
        let mut state = ToolJsonState::default();
        state.init_prompt(Some(vocab.clone()), Some(schema), &[ids.think_open]);

        // Inside `<think>...</think>`, `{` in reasoning text must be ignored.
        feed_text(&mut state, &vocab, "Let us inspect {\"a\": 1} first.");
        assert_eq!(state.brace_depth(), 0);
        assert_eq!(state.propose_deterministic_drafts(7), None);
        state.observe_emitted(ids.think_close);

        // Open `<tool_call>` and emit `"note"` containing escaped quotes `\"`, escaped backslashes `\\`, and fake braces `}`, `, `.
        state.observe_emitted(ids.tool_open);
        feed_text(
            &mut state,
            &vocab,
            "query_racks\n{\"note\": \"escaped \\\"quote\\\", fake }, \\\\\", ",
        );
        assert!(!state.in_string());
        assert!(!state.escaped());
        assert_eq!(state.brace_depth(), 1);
        assert!(state.expecting_key());

        // Next required top-level key is `"filter"`.
        let filter_prop = state.propose_deterministic_drafts(7).unwrap();
        assert_eq!(decode_tokens(&vocab, &filter_prop), "\"filter\": ");

        // Enter nested object + nested array inside `"filter"`: top-level keys must NOT be proposed at depth 2!
        feed_text(&mut state, &vocab, "\"filter\": {\"tags\": [\"a\", ");
        assert_eq!(state.brace_depth(), 2);
        assert!(!state.expecting_key());
        assert_eq!(state.propose_deterministic_drafts(7), None);

        feed_text(&mut state, &vocab, "\"b\"], ");
        assert_eq!(state.brace_depth(), 2);
        assert_eq!(state.propose_deterministic_drafts(7), None);

        // Close nested `"filter"` object (`}`) and emit `, `: brace_depth returns to 1 and proposes `"rack_id": "`!
        feed_text(&mut state, &vocab, "\"dc\": 1}, ");
        assert_eq!(state.brace_depth(), 1);
        assert!(state.expecting_key());
        let rack_prop = state.propose_deterministic_drafts(7).unwrap();
        assert_eq!(decode_tokens(&vocab, &rack_prop), "\"rack_id\": \"");
    }

    #[test]
    fn sanitizer_clamps_premature_turn_tokens_and_illegal_control_bytes_in_open_tool_json() {
        let (vocab, ids) = build_test_vocab();
        let tool = make_tool(
            "get_rack_status",
            json!({
                "type": "object",
                "properties": { "rack_id": { "type": "string" } },
                "required": ["rack_id"]
            }),
        );
        let schema = Arc::new(PreTokenizedTools::new(&[tool], &vocab));
        let mut state = ToolJsonState::default();
        assert!(!state.is_active());
        state.init_prompt(Some(vocab.clone()), Some(schema), &[]);
        assert!(state.is_active());

        state.observe_emitted(ids.tool_open);
        feed_text(&mut state, &vocab, "get_rack_status\n{\"rack_id\": \"R-");
        assert!(state.in_tool_call());
        assert!(state.in_string());
        assert_eq!(state.brace_depth(), 1);

        // Case 1: Premature `<|observation|>` and `<|endoftext|>` at index j = 2 while string + braces + `<tool_call>` are open.
        let mut drafts = vocab.tokenize_str("42");
        assert_eq!(drafts.len(), 2);
        drafts.extend_from_slice(&[ids.observation, ids.eos, ids.user]);
        let clamped_at = state.sanitize_draft_tokens(&mut drafts, &[ids.eos]);
        assert_eq!(clamped_at, Some(2));
        assert_eq!(drafts.len(), 5);
        assert!(!drafts.contains(&ids.observation));
        assert!(!drafts.contains(&ids.eos));
        assert!(!drafts.contains(&ids.user));
        // Replaced tail cleanly closes `"`, `}`, `</tool_call>`!
        assert_eq!(
            drafts[2..],
            [
                vocab.tokenize_str("\"")[0],
                vocab.tokenize_str("}")[0],
                ids.tool_close,
            ]
        );

        // Case 2: Unescaped raw newline (`0x0A < 0x20`) inside an open JSON string at index j = 1 is sanitized.
        let mut raw_nl_drafts = vec![
            vocab.tokenize_str("9")[0],
            vocab.tokenize_str("\n")[0],
            vocab.tokenize_str("x")[0],
        ];
        assert_eq!(
            state.sanitize_draft_tokens(&mut raw_nl_drafts, &[ids.eos]),
            Some(1)
        );
        assert_eq!(raw_nl_drafts[1], vocab.tokenize_str("\"")[0]);

        // Case 3: Closing `"` followed by `\n` OUTSIDE string is legal whitespace, while `0x07` control byte outside string is sanitized!
        let mut outside_ws_drafts = vec![
            vocab.tokenize_str("\"")[0],
            vocab.tokenize_str("\n")[0],
            0x07_u32,
            vocab.tokenize_str("}")[0],
        ];
        assert_eq!(
            state.sanitize_draft_tokens(&mut outside_ws_drafts, &[ids.eos]),
            Some(2)
        );

        // Case 4: Legitimate `"}` + `</tool_call>` followed by `<|endoftext|>` is NOT clamped because `<tool_call>` closed cleanly!
        let mut valid_finish = vec![
            vocab.tokenize_str("\"")[0],
            vocab.tokenize_str("}")[0],
            ids.tool_close,
            ids.eos,
        ];
        let expected = valid_finish.clone();
        assert_eq!(
            state.sanitize_draft_tokens(&mut valid_finish, &[ids.eos]),
            None
        );
        assert_eq!(valid_finish, expected);
    }

    #[test]
    fn boost_drafts_supports_json_envelope_and_glm_xml_arg_tags() {
        let (vocab, ids) = build_test_vocab();
        let tool = make_tool(
            "get_rack_power",
            json!({
                "type": "object",
                "properties": {
                    "rack_id": { "type": "string" },
                    "watts": { "type": "integer" }
                },
                "required": ["rack_id", "watts"]
            }),
        );
        let schema = Arc::new(PreTokenizedTools::new(std::slice::from_ref(&tool), &vocab));

        // JSON envelope: `<tool_call>{"name": "get_rack_power", "arguments": {`
        let mut env_state = ToolJsonState::default();
        env_state.init_prompt(Some(vocab.clone()), Some(schema), &[]);
        env_state.observe_emitted(ids.tool_open);
        feed_text(
            &mut env_state,
            &vocab,
            "{\"name\": \"get_rack_power\", \"arguments\": {",
        );
        assert_eq!(env_state.active_tool_name(), Some("get_rack_power"));
        let mut drafts = vec![ids.observation; 7];
        env_state.boost_drafts(&mut drafts, 7, &[ids.eos]);
        assert_eq!(drafts.len(), 7);
        assert!(decode_tokens(&vocab, &drafts).starts_with("\"rack_id\": \""));
        assert!(!drafts.contains(&ids.observation));

        // GLM XML format (`chat_template.agent-low.jinja`): `<arg_key>`..`</arg_value>` special tokens.
        let mut tokens: Vec<Vec<u8>> = (0_u8..=127).map(|b| vec![b]).collect();
        for merged in ["get_", "rack", "_id", "power", "watts"] {
            tokens.push(merged.as_bytes().to_vec());
        }
        let push_special = |tokens: &mut Vec<Vec<u8>>, name: &str| -> u32 {
            let id = tokens.len() as u32;
            let mut raw = vec![TokTrie::SPECIAL_TOKEN_MARKER];
            raw.extend_from_slice(name.as_bytes());
            tokens.push(raw);
            id
        };
        let xml_eos = push_special(&mut tokens, "<|endoftext|>");
        let xml_open = push_special(&mut tokens, "<tool_call>");
        let xml_close = push_special(&mut tokens, "</tool_call>");
        let ak_open = push_special(&mut tokens, "<arg_key>");
        let ak_close = push_special(&mut tokens, "</arg_key>");
        let av_open = push_special(&mut tokens, "<arg_value>");
        let av_close = push_special(&mut tokens, "</arg_value>");
        let trie = TokTrie::from(&TokRxInfo::new(tokens.len() as u32, xml_eos), &tokens);
        let xml_vocab = Arc::new(ToolDraftVocab::from_tok_env(
            Arc::new(TestTokEnv { trie }),
            &[xml_eos],
        ));
        let xml_schema = Arc::new(PreTokenizedTools::new(&[tool], &xml_vocab));

        let mut xml_state = ToolJsonState::default();
        xml_state.init_prompt(Some(xml_vocab.clone()), Some(xml_schema), &[]);
        xml_state.observe_emitted(xml_open);

        // Single-tool `<tool_call>` on GLM XML tokenizer proposes `get_rack_power<arg_key>rack_id</arg_key><arg_value>`.
        let header_prop = xml_state.propose_deterministic_drafts(16).unwrap();
        assert_eq!(
            decode_tokens(&xml_vocab, &header_prop),
            "get_rack_power<arg_key>rack_id</arg_key><arg_value>"
        );
        for &tok in &header_prop {
            xml_state.observe_emitted(tok);
        }
        assert_eq!(xml_state.active_tool_name(), Some("get_rack_power"));

        // Premature `</tool_call>` inside open `<arg_value>` is sanitized to `</arg_value></tool_call>`.
        let mut bad_xml_drafts = vec![xml_vocab.tokenize_str("R")[0], xml_close, xml_eos];
        assert_eq!(
            xml_state.sanitize_draft_tokens(&mut bad_xml_drafts, &[xml_eos]),
            Some(1)
        );
        assert_eq!(bad_xml_drafts[1..], [av_close, xml_close]);

        // After closing first `<arg_value>`, next required key `<arg_key>watts</arg_key><arg_value>` is proposed!
        feed_text(&mut xml_state, &xml_vocab, "R-42");
        xml_state.observe_emitted(av_close);
        let second_xml = xml_state.propose_deterministic_drafts(16).unwrap();
        assert_eq!(second_xml[0], ak_open);
        assert_eq!(second_xml[second_xml.len() - 2], ak_close);
        assert_eq!(second_xml[second_xml.len() - 1], av_open);
        assert_eq!(
            decode_tokens(&xml_vocab, &second_xml),
            "<arg_key>watts</arg_key><arg_value>"
        );
    }
}
