use candle_core::Result;
use mistralrs_mcp::CalledFunction;
use uuid::Uuid;

use crate::tools::parsers::qwen::{
    is_valid_glm_tool_name, FUNCTION_OPEN, GLM_ARG_KEY_CLOSE, GLM_ARG_KEY_OPEN,
    GLM_ARG_VALUE_CLOSE, GLM_ARG_VALUE_OPEN,
};
use crate::tools::{
    coerce_schema_property_value, is_streamable_string_property, tool_has_schema_properties,
    tool_schema_property, ToolCallResponse, ToolCallType, ToolCallingMatcher, QWEN_TOOL_CALL_CLOSE,
    QWEN_TOOL_CALL_OPEN,
};

const NULL_LITERAL: &str = "null";

pub(crate) fn trailing_prefix_len(text: &str, tag: &str) -> usize {
    let bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let max_len = bytes.len().min(tag_bytes.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if bytes[bytes.len() - len..] == tag_bytes[..len] {
            return len;
        }
    }
    0
}

pub(crate) fn ends_with_opener_prefix(text: &str) -> bool {
    trailing_prefix_len(text, QWEN_TOOL_CALL_OPEN) > 0
}

fn append_json_escaped_str(out: &mut String, text: &str) {
    if text.is_empty() {
        return;
    }
    let encoded = serde_json::to_string(text).expect("infallible string serialization");
    out.push_str(&encoded[1..encoded.len() - 1]);
}

fn push_tool_delta(
    deltas: &mut Vec<ToolCallResponse>,
    index: usize,
    initial: Option<(String, String)>,
    arguments: &str,
) {
    if let Some(last) = deltas.last_mut().filter(|tc| tc.index == index) {
        last.function.arguments.push_str(arguments);
        return;
    }
    if let Some((id, name)) = initial {
        deltas.push(ToolCallResponse {
            index,
            id,
            tp: ToolCallType::Function,
            function: CalledFunction {
                name,
                arguments: arguments.to_string(),
            },
        });
    } else if !arguments.is_empty() {
        deltas.push(ToolCallResponse {
            index,
            id: String::new(),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: String::new(),
                arguments: arguments.to_string(),
            },
        });
    }
}

enum GlmValueScan {
    Closed {
        value_end: usize,
        after_close: usize,
    },
    Open {
        safe_len: usize,
    },
}

// Matches qwen.rs `split_tag_value`: `</arg_value>` only closes when followed by `<arg_key>` or `</tool_call>`.
fn scan_glm_arg_value(rem: &str, is_done: bool) -> GlmValueScan {
    let mut search_from = 0;
    while let Some(rel_idx) = rem[search_from..].find(GLM_ARG_VALUE_CLOSE) {
        let idx = search_from + rel_idx;
        let after_close = idx + GLM_ARG_VALUE_CLOSE.len();
        let next = rem[after_close..].trim_start();
        if next.starts_with(GLM_ARG_KEY_OPEN) || next.starts_with(QWEN_TOOL_CALL_CLOSE) {
            return GlmValueScan::Closed {
                value_end: idx,
                after_close,
            };
        }
        if !is_done
            && (next.is_empty()
                || GLM_ARG_KEY_OPEN.starts_with(next)
                || QWEN_TOOL_CALL_CLOSE.starts_with(next))
        {
            return GlmValueScan::Open { safe_len: idx };
        }
        search_from = after_close;
    }
    let hold = if is_done {
        0
    } else {
        trailing_prefix_len(&rem[search_from..], GLM_ARG_VALUE_CLOSE)
    };
    GlmValueScan::Open {
        safe_len: rem.len() - hold,
    }
}

fn emit_glm_string_chunk(
    quote_opened: &mut bool,
    null_buf: &mut String,
    chunk: &str,
    is_closing: bool,
    out: &mut String,
) {
    if !*quote_opened {
        null_buf.push_str(chunk);
        let still_null_prefix = null_buf.len() <= NULL_LITERAL.len()
            && NULL_LITERAL[..null_buf.len()].eq_ignore_ascii_case(null_buf);
        if is_closing {
            if null_buf.eq_ignore_ascii_case(NULL_LITERAL) {
                out.push_str(NULL_LITERAL);
            } else {
                *quote_opened = true;
                out.push('"');
                append_json_escaped_str(out, null_buf);
                out.push('"');
            }
            null_buf.clear();
        } else if !still_null_prefix {
            *quote_opened = true;
            out.push('"');
            append_json_escaped_str(out, null_buf);
            null_buf.clear();
        }
    } else {
        append_json_escaped_str(out, chunk);
        if is_closing {
            out.push('"');
        }
    }
}

enum JsonHeaderScan {
    Incomplete,
    Defer,
    Ready {
        tool_name: String,
        args_open_offset: usize,
    },
}

fn skip_ascii_ws(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    pos
}

fn scan_json_string(rem: &str, start: usize) -> std::result::Result<Option<(String, usize)>, ()> {
    let bytes = rem.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return Err(());
    }
    let mut escaped = false;
    for (offset, &byte) in bytes[start + 1..].iter().enumerate() {
        let idx = start + 1 + offset;
        if escaped {
            escaped = false;
        } else if byte == b'\\' {
            escaped = true;
        } else if byte == b'"' {
            let parsed = serde_json::from_str::<String>(&rem[start..=idx]).map_err(|_| ())?;
            return Ok(Some((parsed, idx + 1)));
        }
    }
    Ok(None)
}

fn scan_canonical_json_header(rem: &str) -> JsonHeaderScan {
    let bytes = rem.as_bytes();
    if bytes.first() != Some(&b'{') {
        return JsonHeaderScan::Defer;
    }
    let pos = skip_ascii_ws(bytes, 1);
    if pos >= bytes.len() {
        return JsonHeaderScan::Incomplete;
    }
    let (first_key, pos) = match scan_json_string(rem, pos) {
        Ok(Some(res)) => res,
        Ok(None) => return JsonHeaderScan::Incomplete,
        Err(()) => return JsonHeaderScan::Defer,
    };
    if first_key != "name" && first_key != "function" {
        return JsonHeaderScan::Defer;
    }
    let pos = skip_ascii_ws(bytes, pos);
    if pos >= bytes.len() {
        return JsonHeaderScan::Incomplete;
    }
    if bytes[pos] != b':' {
        return JsonHeaderScan::Defer;
    }
    let pos = skip_ascii_ws(bytes, pos + 1);
    if pos >= bytes.len() {
        return JsonHeaderScan::Incomplete;
    }
    let (tool_name, pos) = match scan_json_string(rem, pos) {
        Ok(Some(res)) => res,
        Ok(None) => return JsonHeaderScan::Incomplete,
        Err(()) => return JsonHeaderScan::Defer,
    };
    let pos = skip_ascii_ws(bytes, pos);
    if pos >= bytes.len() {
        return JsonHeaderScan::Incomplete;
    }
    if bytes[pos] != b',' {
        return JsonHeaderScan::Defer;
    }
    let pos = skip_ascii_ws(bytes, pos + 1);
    if pos >= bytes.len() {
        return JsonHeaderScan::Incomplete;
    }
    let (second_key, pos) = match scan_json_string(rem, pos) {
        Ok(Some(res)) => res,
        Ok(None) => return JsonHeaderScan::Incomplete,
        Err(()) => return JsonHeaderScan::Defer,
    };
    if second_key != "arguments" && second_key != "parameters" {
        return JsonHeaderScan::Defer;
    }
    let pos = skip_ascii_ws(bytes, pos);
    if pos >= bytes.len() {
        return JsonHeaderScan::Incomplete;
    }
    if bytes[pos] != b':' {
        return JsonHeaderScan::Defer;
    }
    let pos = skip_ascii_ws(bytes, pos + 1);
    if pos >= bytes.len() {
        return JsonHeaderScan::Incomplete;
    }
    if bytes[pos] == b'{' {
        JsonHeaderScan::Ready {
            tool_name,
            args_open_offset: pos,
        }
    } else {
        JsonHeaderScan::Defer
    }
}

#[derive(Debug)]
enum StreamPhase {
    Start,
    BetweenBlocks,
    DetectFormat {
        block_start: usize,
    },
    GlmName,
    GlmNextArg {
        index: usize,
        tool_name: String,
        has_properties: bool,
        arg_count: usize,
    },
    GlmStreamString {
        index: usize,
        tool_name: String,
        has_properties: bool,
        arg_count: usize,
        quote_opened: bool,
        null_buf: String,
    },
    GlmBufferCoerced {
        index: usize,
        tool_name: String,
        has_properties: bool,
        arg_count: usize,
        needs_comma: bool,
        key: String,
    },
    JsonHeader {
        block_start: usize,
    },
    JsonArgs {
        index: usize,
        brace_depth: usize,
        in_string: bool,
        escaped: bool,
    },
    DeferredUntilClose {
        block_start: usize,
    },
    WaitCloseTag {
        count_completion: bool,
    },
    SkipUntilClose,
}

impl Default for StreamPhase {
    fn default() -> Self {
        Self::Start
    }
}

pub(crate) struct QwenStreamOutput {
    pub tool_calls: Vec<ToolCallResponse>,
    pub trailing_content: Option<String>,
}

#[derive(Default, Debug)]
pub(crate) struct QwenToolStreamState {
    cursor: usize,
    next_index: usize,
    completed_calls: usize,
    emitted_any: bool,
    saw_unknown_tool: bool,
    phase: StreamPhase,
}

impl QwenToolStreamState {
    pub(crate) fn completed_calls(&self) -> usize {
        self.completed_calls
    }

    pub(crate) fn emitted_any(&self) -> bool {
        self.emitted_any
    }

    pub(crate) fn saw_unknown_tool(&self) -> bool {
        self.saw_unknown_tool
    }

    pub(crate) fn has_open_block(&self) -> bool {
        !matches!(self.phase, StreamPhase::Start | StreamPhase::BetweenBlocks)
    }

    // `text` begins at the first `<tool_call>` tag in the turn.
    pub(crate) fn step(
        &mut self,
        text: &str,
        matcher: &ToolCallingMatcher,
        is_done: bool,
    ) -> Result<QwenStreamOutput> {
        let mut deltas = Vec::new();
        let mut extra_content = String::new();

        loop {
            if self.cursor > text.len() {
                break;
            }
            let rem = &text[self.cursor..];
            let phase = std::mem::take(&mut self.phase);

            match phase {
                StreamPhase::Start => {
                    let Some(_) = rem.strip_prefix(QWEN_TOOL_CALL_OPEN) else {
                        self.phase = StreamPhase::Start;
                        break;
                    };
                    let block_start = self.cursor;
                    self.cursor += QWEN_TOOL_CALL_OPEN.len();
                    self.phase = StreamPhase::DetectFormat { block_start };
                }

                StreamPhase::BetweenBlocks => {
                    let ws_len = rem.len() - rem.trim_start().len();
                    let after_ws = &rem[ws_len..];
                    if after_ws.is_empty() {
                        self.phase = StreamPhase::BetweenBlocks;
                        break;
                    }
                    if after_ws.starts_with(QWEN_TOOL_CALL_OPEN) {
                        let block_start = self.cursor + ws_len;
                        self.cursor = block_start + QWEN_TOOL_CALL_OPEN.len();
                        self.phase = StreamPhase::DetectFormat { block_start };
                        continue;
                    }
                    if !is_done && QWEN_TOOL_CALL_OPEN.starts_with(after_ws) {
                        self.phase = StreamPhase::BetweenBlocks;
                        break;
                    }
                    if let Some(next_open) = rem.find(QWEN_TOOL_CALL_OPEN) {
                        extra_content.push_str(&rem[..next_open]);
                        let block_start = self.cursor + next_open;
                        self.cursor = block_start + QWEN_TOOL_CALL_OPEN.len();
                        self.phase = StreamPhase::DetectFormat { block_start };
                        continue;
                    }
                    if is_done {
                        extra_content.push_str(rem);
                        self.cursor = text.len();
                    }
                    self.phase = StreamPhase::BetweenBlocks;
                    break;
                }

                StreamPhase::DetectFormat { block_start } => {
                    let ws_len = rem.len() - rem.trim_start().len();
                    let after_ws = &rem[ws_len..];
                    if after_ws.is_empty() {
                        self.phase = StreamPhase::DetectFormat { block_start };
                        break;
                    }
                    self.cursor += ws_len;
                    if after_ws.starts_with(QWEN_TOOL_CALL_CLOSE) {
                        self.cursor += QWEN_TOOL_CALL_CLOSE.len();
                        self.phase = StreamPhase::BetweenBlocks;
                    } else if after_ws.starts_with(FUNCTION_OPEN) {
                        self.phase = StreamPhase::DeferredUntilClose { block_start };
                    } else if after_ws.starts_with('<') {
                        if !is_done
                            && (FUNCTION_OPEN.starts_with(after_ws)
                                || QWEN_TOOL_CALL_CLOSE.starts_with(after_ws))
                        {
                            self.cursor -= ws_len;
                            self.phase = StreamPhase::DetectFormat { block_start };
                            break;
                        }
                        self.phase = StreamPhase::SkipUntilClose;
                    } else if after_ws.starts_with('{') {
                        self.phase = StreamPhase::JsonHeader { block_start };
                    } else {
                        self.phase = StreamPhase::GlmName;
                    }
                }

                StreamPhase::GlmName => {
                    let key_pos = rem.find(GLM_ARG_KEY_OPEN);
                    let close_pos = rem.find(QWEN_TOOL_CALL_CLOSE);
                    let first_tag = match (key_pos, close_pos) {
                        (Some(k), Some(c)) if c < k => Some((c, true)),
                        (Some(k), _) => Some((k, false)),
                        (None, Some(c)) => Some((c, true)),
                        (None, None) => None,
                    };

                    if let Some((pos, is_close)) = first_tag {
                        let name = rem[..pos].trim();
                        if is_close {
                            self.cursor += pos + QWEN_TOOL_CALL_CLOSE.len();
                            self.phase = StreamPhase::BetweenBlocks;
                            if is_valid_glm_tool_name(name) {
                                if matcher.is_known_tool(name) {
                                    let index = self.next_index;
                                    self.next_index += 1;
                                    let id = format!("call-{}", Uuid::new_v4());
                                    self.emitted_any = true;
                                    self.completed_calls += 1;
                                    push_tool_delta(
                                        &mut deltas,
                                        index,
                                        Some((id, name.to_string())),
                                        "{}",
                                    );
                                } else {
                                    tracing::warn!("Dropping hallucinated tool call `{name}`");
                                    self.saw_unknown_tool = true;
                                }
                            }
                            continue;
                        }

                        self.cursor += pos;
                        if !is_valid_glm_tool_name(name) {
                            self.phase = StreamPhase::SkipUntilClose;
                            continue;
                        }
                        if !matcher.is_known_tool(name) {
                            tracing::warn!("Dropping hallucinated tool call `{name}`");
                            self.saw_unknown_tool = true;
                            self.phase = StreamPhase::SkipUntilClose;
                            continue;
                        }
                        let index = self.next_index;
                        self.next_index += 1;
                        let id = format!("call-{}", Uuid::new_v4());
                        let has_properties = tool_has_schema_properties(matcher.tool_by_name(name));
                        self.emitted_any = true;
                        push_tool_delta(&mut deltas, index, Some((id, name.to_string())), "{");
                        self.phase = StreamPhase::GlmNextArg {
                            index,
                            tool_name: name.to_string(),
                            has_properties,
                            arg_count: 0,
                        };
                        continue;
                    }

                    let hold = trailing_prefix_len(rem, GLM_ARG_KEY_OPEN)
                        .max(trailing_prefix_len(rem, QWEN_TOOL_CALL_CLOSE));
                    let candidate = rem[..rem.len() - hold].trim();
                    if !candidate.is_empty() && !is_valid_glm_tool_name(candidate) {
                        self.phase = StreamPhase::SkipUntilClose;
                        continue;
                    }
                    self.phase = StreamPhase::GlmName;
                    break;
                }

                StreamPhase::GlmNextArg {
                    index,
                    tool_name,
                    has_properties,
                    arg_count,
                } => {
                    let ws_len = rem.len() - rem.trim_start().len();
                    let after_ws = &rem[ws_len..];
                    if after_ws.is_empty() {
                        self.phase = StreamPhase::GlmNextArg {
                            index,
                            tool_name,
                            has_properties,
                            arg_count,
                        };
                        break;
                    }
                    if after_ws.starts_with(QWEN_TOOL_CALL_CLOSE) {
                        self.cursor += ws_len + QWEN_TOOL_CALL_CLOSE.len();
                        push_tool_delta(&mut deltas, index, None, "}");
                        self.completed_calls += 1;
                        self.phase = StreamPhase::BetweenBlocks;
                        continue;
                    }
                    if after_ws.starts_with(GLM_ARG_KEY_OPEN) {
                        let after_key_open = &after_ws[GLM_ARG_KEY_OPEN.len()..];
                        let Some(key_close_pos) = after_key_open.find(GLM_ARG_KEY_CLOSE) else {
                            self.phase = StreamPhase::GlmNextArg {
                                index,
                                tool_name,
                                has_properties,
                                arg_count,
                            };
                            break;
                        };
                        let key_raw = &after_key_open[..key_close_pos];
                        let key = key_raw.trim();
                        if key.is_empty() || key_raw.contains('\n') {
                            self.phase = StreamPhase::SkipUntilClose;
                            continue;
                        }
                        let after_key_close =
                            &after_key_open[key_close_pos + GLM_ARG_KEY_CLOSE.len()..];
                        let val_ws_len = after_key_close.len() - after_key_close.trim_start().len();
                        let after_val_ws = &after_key_close[val_ws_len..];
                        if after_val_ws.is_empty()
                            || (!is_done
                                && GLM_ARG_VALUE_OPEN.starts_with(after_val_ws)
                                && !after_val_ws.starts_with(GLM_ARG_VALUE_OPEN))
                        {
                            self.phase = StreamPhase::GlmNextArg {
                                index,
                                tool_name,
                                has_properties,
                                arg_count,
                            };
                            break;
                        }
                        if !after_val_ws.starts_with(GLM_ARG_VALUE_OPEN) {
                            self.phase = StreamPhase::SkipUntilClose;
                            continue;
                        }
                        self.cursor += ws_len
                            + GLM_ARG_KEY_OPEN.len()
                            + key_close_pos
                            + GLM_ARG_KEY_CLOSE.len()
                            + val_ws_len
                            + GLM_ARG_VALUE_OPEN.len();

                        let prop = tool_schema_property(matcher.tool_by_name(&tool_name), key);
                        let needs_comma = arg_count > 0;
                        let comma = if needs_comma { "," } else { "" };
                        let key_json =
                            serde_json::to_string(key).expect("infallible string serialization");
                        let next_arg_count = arg_count + 1;

                        if is_streamable_string_property(prop) {
                            if has_properties {
                                push_tool_delta(
                                    &mut deltas,
                                    index,
                                    None,
                                    &format!("{comma}{key_json}:"),
                                );
                                self.phase = StreamPhase::GlmStreamString {
                                    index,
                                    tool_name,
                                    has_properties,
                                    arg_count: next_arg_count,
                                    quote_opened: false,
                                    null_buf: String::new(),
                                };
                            } else {
                                push_tool_delta(
                                    &mut deltas,
                                    index,
                                    None,
                                    &format!("{comma}{key_json}:\""),
                                );
                                self.phase = StreamPhase::GlmStreamString {
                                    index,
                                    tool_name,
                                    has_properties,
                                    arg_count: next_arg_count,
                                    quote_opened: true,
                                    null_buf: String::new(),
                                };
                            }
                        } else {
                            self.phase = StreamPhase::GlmBufferCoerced {
                                index,
                                tool_name,
                                has_properties,
                                arg_count: next_arg_count,
                                needs_comma,
                                key: key.to_string(),
                            };
                        }
                        continue;
                    }
                    if !is_done
                        && (QWEN_TOOL_CALL_CLOSE.starts_with(after_ws)
                            || GLM_ARG_KEY_OPEN.starts_with(after_ws))
                    {
                        self.phase = StreamPhase::GlmNextArg {
                            index,
                            tool_name,
                            has_properties,
                            arg_count,
                        };
                        break;
                    }
                    self.phase = StreamPhase::SkipUntilClose;
                }

                StreamPhase::GlmStreamString {
                    index,
                    tool_name,
                    has_properties,
                    arg_count,
                    mut quote_opened,
                    mut null_buf,
                } => match scan_glm_arg_value(rem, is_done) {
                    GlmValueScan::Closed {
                        value_end,
                        after_close,
                    } => {
                        let mut chunk_json = String::new();
                        emit_glm_string_chunk(
                            &mut quote_opened,
                            &mut null_buf,
                            &rem[..value_end],
                            true,
                            &mut chunk_json,
                        );
                        push_tool_delta(&mut deltas, index, None, &chunk_json);
                        self.cursor += after_close;
                        self.phase = StreamPhase::GlmNextArg {
                            index,
                            tool_name,
                            has_properties,
                            arg_count,
                        };
                    }
                    GlmValueScan::Open { safe_len } => {
                        if safe_len > 0 || (is_done && !null_buf.is_empty() && !quote_opened) {
                            let mut chunk_json = String::new();
                            if is_done && !quote_opened {
                                quote_opened = true;
                                chunk_json.push('"');
                                append_json_escaped_str(&mut chunk_json, &null_buf);
                                null_buf.clear();
                                append_json_escaped_str(&mut chunk_json, &rem[..safe_len]);
                            } else {
                                emit_glm_string_chunk(
                                    &mut quote_opened,
                                    &mut null_buf,
                                    &rem[..safe_len],
                                    false,
                                    &mut chunk_json,
                                );
                            }
                            push_tool_delta(&mut deltas, index, None, &chunk_json);
                            self.cursor += safe_len;
                        }
                        self.phase = StreamPhase::GlmStreamString {
                            index,
                            tool_name,
                            has_properties,
                            arg_count,
                            quote_opened,
                            null_buf,
                        };
                        break;
                    }
                },

                StreamPhase::GlmBufferCoerced {
                    index,
                    tool_name,
                    has_properties,
                    arg_count,
                    needs_comma,
                    key,
                } => match scan_glm_arg_value(rem, is_done) {
                    GlmValueScan::Closed {
                        value_end,
                        after_close,
                    } => {
                        let raw_val = &rem[..value_end];
                        let value = if has_properties {
                            let prop = tool_schema_property(matcher.tool_by_name(&tool_name), &key);
                            coerce_schema_property_value(raw_val, prop)
                        } else {
                            serde_json::Value::String(raw_val.to_string())
                        };
                        let comma = if needs_comma { "," } else { "" };
                        let key_json =
                            serde_json::to_string(&key).expect("infallible string serialization");
                        let val_json =
                            serde_json::to_string(&value).expect("infallible value serialization");
                        push_tool_delta(
                            &mut deltas,
                            index,
                            None,
                            &format!("{comma}{key_json}:{val_json}"),
                        );
                        self.cursor += after_close;
                        self.phase = StreamPhase::GlmNextArg {
                            index,
                            tool_name,
                            has_properties,
                            arg_count,
                        };
                    }
                    GlmValueScan::Open { .. } => {
                        self.phase = StreamPhase::GlmBufferCoerced {
                            index,
                            tool_name,
                            has_properties,
                            arg_count,
                            needs_comma,
                            key,
                        };
                        break;
                    }
                },

                StreamPhase::JsonHeader { block_start } => match scan_canonical_json_header(rem) {
                    JsonHeaderScan::Incomplete => {
                        self.phase = StreamPhase::JsonHeader { block_start };
                        break;
                    }
                    JsonHeaderScan::Defer => {
                        self.phase = StreamPhase::DeferredUntilClose { block_start };
                    }
                    JsonHeaderScan::Ready {
                        tool_name,
                        args_open_offset,
                    } => {
                        if !matcher.is_known_tool(&tool_name) {
                            tracing::warn!("Dropping hallucinated tool call `{tool_name}`");
                            self.saw_unknown_tool = true;
                            self.phase = StreamPhase::SkipUntilClose;
                            continue;
                        }
                        let index = self.next_index;
                        self.next_index += 1;
                        let id = format!("call-{}", Uuid::new_v4());
                        self.emitted_any = true;
                        push_tool_delta(&mut deltas, index, Some((id, tool_name)), "{");
                        self.cursor += args_open_offset + 1;
                        self.phase = StreamPhase::JsonArgs {
                            index,
                            brace_depth: 1,
                            in_string: false,
                            escaped: false,
                        };
                    }
                },

                StreamPhase::JsonArgs {
                    index,
                    mut brace_depth,
                    mut in_string,
                    mut escaped,
                } => {
                    let mut emit_len = 0;
                    for (byte_idx, ch) in rem.char_indices() {
                        let next_idx = byte_idx + ch.len_utf8();
                        if in_string {
                            if escaped {
                                escaped = false;
                            } else if ch == '\\' {
                                escaped = true;
                            } else if ch == '"' {
                                in_string = false;
                            }
                            emit_len = next_idx;
                        } else {
                            match ch {
                                '"' => {
                                    in_string = true;
                                    emit_len = next_idx;
                                }
                                '{' => {
                                    brace_depth += 1;
                                    emit_len = next_idx;
                                }
                                '}' => {
                                    brace_depth -= 1;
                                    emit_len = next_idx;
                                    if brace_depth == 0 {
                                        break;
                                    }
                                }
                                _ => {
                                    emit_len = next_idx;
                                }
                            }
                        }
                    }
                    if emit_len > 0 {
                        push_tool_delta(&mut deltas, index, None, &rem[..emit_len]);
                        self.cursor += emit_len;
                    }
                    if brace_depth == 0 {
                        self.phase = StreamPhase::WaitCloseTag {
                            count_completion: true,
                        };
                    } else {
                        self.phase = StreamPhase::JsonArgs {
                            index,
                            brace_depth,
                            in_string,
                            escaped,
                        };
                        break;
                    }
                }

                StreamPhase::DeferredUntilClose { block_start } => {
                    let Some(close_pos) = rem.find(QWEN_TOOL_CALL_CLOSE) else {
                        self.phase = StreamPhase::DeferredUntilClose { block_start };
                        break;
                    };
                    let block_end = self.cursor + close_pos + QWEN_TOOL_CALL_CLOSE.len();
                    let block = &text[block_start..block_end];
                    self.cursor = block_end;
                    let (calls, saw_unknown) = matcher
                        .parse_qwen_block(block, self.next_index)
                        .map_err(candle_core::Error::msg)?;
                    if saw_unknown {
                        self.saw_unknown_tool = true;
                    }
                    if !calls.is_empty() {
                        self.next_index += calls.len();
                        self.completed_calls += calls.len();
                        self.emitted_any = true;
                        deltas.extend(calls);
                    }
                    self.phase = StreamPhase::BetweenBlocks;
                }

                StreamPhase::WaitCloseTag { count_completion } => {
                    let Some(close_pos) = rem.find(QWEN_TOOL_CALL_CLOSE) else {
                        self.phase = StreamPhase::WaitCloseTag { count_completion };
                        break;
                    };
                    self.cursor += close_pos + QWEN_TOOL_CALL_CLOSE.len();
                    if count_completion {
                        self.completed_calls += 1;
                    }
                    self.phase = StreamPhase::BetweenBlocks;
                }

                StreamPhase::SkipUntilClose => {
                    let Some(close_pos) = rem.find(QWEN_TOOL_CALL_CLOSE) else {
                        self.phase = StreamPhase::SkipUntilClose;
                        break;
                    };
                    self.cursor += close_pos + QWEN_TOOL_CALL_CLOSE.len();
                    self.phase = StreamPhase::BetweenBlocks;
                }
            }
        }

        let trailing_content = (!extra_content.is_empty()).then_some(extra_content);
        Ok(QwenStreamOutput {
            tool_calls: deltas,
            trailing_content,
        })
    }
}
