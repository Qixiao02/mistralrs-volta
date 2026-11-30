use candle_core::Result;
use llguidance::api::TopLevelGrammar;

use crate::tools::{
    parsers::{
        qwen_stream::{ends_with_opener_prefix, trailing_prefix_len, QwenToolStreamState},
        strip_delimited_segments,
    },
    qwen_more_calls_possible,
    strategy::{
        AtemToolCallStrategy, HarmonyToolCallStrategy, TextToolCallStrategy, ToolCallStrategy,
    },
    ToolCallFormat, ToolCallResponse, ToolCallingMatcher, ToolChoice, QWEN_TOOL_CALL_CLOSE,
    QWEN_TOOL_CALL_OPEN,
};

const REQUIRED_TOOL_CALL_DEADLINE_DIVISOR: usize = 4;
const REQUIRED_TOOL_CALL_DEADLINE_MIN_TOKENS: usize = 1024;
const REQUIRED_TOOL_CALL_DEADLINE_MAX_TOKENS: usize = 4096;

#[derive(Clone, Copy, Debug, Default)]
struct ToolObligation {
    satisfied: bool,
    forced: bool,
}

impl ToolObligation {
    fn unsatisfied(self, requires_tool_call: bool) -> bool {
        requires_tool_call && !self.satisfied
    }

    fn mark_satisfied(&mut self, requires_tool_call: bool) {
        if requires_tool_call {
            self.satisfied = true;
        }
    }

    fn should_force(
        self,
        requires_tool_call: bool,
        max_generation_len: usize,
        remaining: usize,
    ) -> bool {
        if !self.unsatisfied(requires_tool_call) || self.forced {
            return false;
        }
        remaining <= required_tool_call_deadline_tokens(max_generation_len)
    }

    fn mark_forced(&mut self) {
        self.forced = true;
    }

    fn clear_forced(&mut self) {
        self.forced = false;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum ToolGrammarState {
    #[default]
    Inactive,
    Active {
        forced: bool,
    },
}

pub(crate) struct ToolCallParse {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCallResponse>,
    #[allow(dead_code)]
    pub tool_use_still_possible: bool,
    pub tool_use_is_done: bool,
}

impl ToolCallParse {
    fn empty(content: Option<String>) -> Self {
        Self {
            content,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_use_still_possible: false,
            tool_use_is_done: false,
        }
    }
}

pub(crate) struct ToolCallState {
    matcher: ToolCallingMatcher,
    strategy: Box<dyn ToolCallStrategy>,
    grammar: ToolGrammarState,
    obligation: ToolObligation,
    qwen_stream: QwenToolStreamState,
    pending_text: String,
    polled_detection_stream: bool,
    preamble_emitted: bool,
}

impl ToolCallState {
    pub(crate) fn new(
        tool_choice: ToolChoice,
        tools: Option<&[crate::Tool]>,
        preferred_format: Option<ToolCallFormat>,
    ) -> anyhow::Result<Self> {
        let matcher = ToolCallingMatcher::new_with_format(tool_choice, tools, preferred_format)?;
        let strategy: Box<dyn ToolCallStrategy> = match preferred_format {
            Some(ToolCallFormat::Harmony) => Box::new(HarmonyToolCallStrategy::new()?),
            Some(ToolCallFormat::Atem) => {
                Box::new(AtemToolCallStrategy::new(if matcher.allows_tool_call() {
                    matcher.tools()
                } else {
                    None
                }))
            }
            _ => Box::new(TextToolCallStrategy::new(preferred_format)),
        };
        Ok(Self {
            matcher,
            strategy,
            grammar: ToolGrammarState::Inactive,
            obligation: ToolObligation::default(),
            qwen_stream: QwenToolStreamState::default(),
            pending_text: String::new(),
            polled_detection_stream: false,
            preamble_emitted: false,
        })
    }

    pub(crate) fn observe_token(&mut self, token: u32, bytes: &[u8]) {
        self.strategy.observe_token(token, bytes);
    }

    pub(crate) fn requires_special_tokens(&self) -> bool {
        true
    }

    pub(crate) fn has_reasoning(&self) -> bool {
        self.strategy.has_reasoning()
    }

    pub(crate) fn required_tool_call_unsatisfied(&self) -> bool {
        self.obligation
            .unsatisfied(self.matcher.requires_tool_call())
    }

    pub(crate) fn content_delta(&mut self) -> Option<String> {
        self.strategy.content_delta()
    }

    pub(crate) fn reasoning_delta(&mut self) -> Option<String> {
        self.strategy.reasoning_delta()
    }

    pub(crate) fn content(&self) -> Option<String> {
        self.strategy.content()
    }

    pub(crate) fn reasoning_content(&self) -> Option<String> {
        self.strategy.reasoning_content()
    }

    pub(crate) fn finalize(&mut self) {
        self.strategy.finalize();
    }

    pub(crate) fn maybe_activate_continuation_grammar(
        &mut self,
        text: Option<&str>,
    ) -> Option<TopLevelGrammar> {
        if self.grammar != ToolGrammarState::Inactive || !self.matcher.allows_tool_call() {
            return None;
        }
        let tools = self.matcher.tools()?;
        self.strategy.continuation_grammar(text, tools)
    }

    pub(crate) fn maybe_force_required_grammar(
        &mut self,
        remaining: usize,
        max_generation_len: usize,
        force_now: bool,
    ) -> Option<TopLevelGrammar> {
        if self.grammar != ToolGrammarState::Inactive {
            return None;
        }
        let requires_tool_call = self.matcher.requires_tool_call();
        if !self.obligation.unsatisfied(requires_tool_call)
            || (!force_now
                && !self
                    .obligation
                    .should_force(requires_tool_call, max_generation_len, remaining))
        {
            return None;
        }
        let tools = self.matcher.tools()?;
        let boundary = self.strategy.required_boundary();
        Some(self.strategy.required_grammar(tools, boundary))
    }

    pub(crate) fn required_tool_call_deadline_status(
        generated: usize,
        max_generation_len: usize,
    ) -> (usize, usize, usize) {
        let deadline = required_tool_call_deadline_tokens(max_generation_len);
        let remaining = max_generation_len.saturating_sub(generated);
        (generated, remaining, deadline)
    }

    /// Required tool choice and an active grammar both pick a token other than the raw argmax.
    pub(crate) fn blocks_argmax(&self) -> bool {
        self.matcher.requires_tool_call() || !matches!(self.grammar, ToolGrammarState::Inactive)
    }

    pub(crate) fn declared_tools(&self) -> Option<&[crate::Tool]> {
        self.matcher
            .allows_tool_call()
            .then(|| self.matcher.tools())
            .flatten()
    }

    pub(crate) fn mark_grammar_active(&mut self, forced: bool) {
        self.grammar = ToolGrammarState::Active { forced };
        if forced {
            self.obligation.mark_forced();
        }
    }

    pub(crate) fn clear_active_grammar(&mut self) -> bool {
        let ToolGrammarState::Active { forced } = self.grammar else {
            return false;
        };
        self.grammar = ToolGrammarState::Inactive;
        if forced || self.strategy.has_tool_calls() {
            self.obligation
                .mark_satisfied(self.matcher.requires_tool_call());
        }
        self.obligation.clear_forced();
        true
    }

    pub(crate) fn has_unsatisfied_obligation(&self) -> bool {
        self.obligation
            .unsatisfied(self.matcher.requires_tool_call())
    }

    pub(crate) fn is_stop_token_blocked(
        &self,
        tok: u32,
        eos_tok: Option<&[u32]>,
        stop_tokens: &[u32],
    ) -> bool {
        self.obligation
            .unsatisfied(self.matcher.requires_tool_call())
            && (eos_tok.is_some_and(|tokens| tokens.contains(&tok)) || stop_tokens.contains(&tok))
    }

    pub(crate) fn prefix_status(&self, message_prefix: &str) -> Result<(bool, bool)> {
        self.matcher.prefix_could_be_tool(message_prefix)
    }

    pub(crate) fn stops_after_complete_tool_call(&self) -> bool {
        self.strategy.stops_after_complete_tool_call()
    }

    pub(crate) fn complete_if_tool_call(
        &mut self,
        message: &str,
    ) -> anyhow::Result<Vec<ToolCallResponse>> {
        let calls = self.matcher.get_call(message)?;
        if !calls.is_empty() {
            self.obligation
                .mark_satisfied(self.matcher.requires_tool_call());
        }
        Ok(calls)
    }

    pub(crate) fn poll_streaming_tool_calls(
        &mut self,
        detection_text: &str,
        has_external_reasoning: bool,
    ) -> Result<ToolCallParse> {
        let still_open = || ToolCallParse {
            content: None,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_use_still_possible: true,
            tool_use_is_done: false,
        };
        if self.strategy.has_reasoning() || !self.matcher.supports_qwen_streaming() {
            return Ok(still_open());
        }
        if self.matcher.preferred_format().is_none() && detection_text.contains("<|tool_call>") {
            return Ok(still_open());
        }
        let Some(first_open) = detection_text.find(QWEN_TOOL_CALL_OPEN) else {
            return Ok(still_open());
        };

        self.polled_detection_stream = true;
        let pre_content = if !has_external_reasoning && !self.preamble_emitted {
            self.preamble_emitted = true;
            let pre = detection_text[..first_open].trim_start();
            (!pre.is_empty()).then(|| pre.to_string())
        } else {
            None
        };

        let out = self
            .qwen_stream
            .step(&detection_text[first_open..], &self.matcher, false)?;
        Ok(ToolCallParse {
            content: pre_content,
            reasoning_content: None,
            tool_calls: out.tool_calls,
            tool_use_still_possible: true,
            tool_use_is_done: false,
        })
    }

    pub(crate) fn parse_streaming(
        &mut self,
        content_delta: Option<String>,
        raw_delta: &str,
        parser_text: Option<&str>,
        has_external_reasoning: bool,
        is_done: bool,
    ) -> Result<ToolCallParse> {
        if self.strategy.has_reasoning() {
            if is_done && self.strategy.has_tool_calls() {
                return Ok(ToolCallParse {
                    content: content_delta,
                    reasoning_content: None,
                    tool_calls: self.strategy.finalize_tool_calls(),
                    tool_use_still_possible: false,
                    tool_use_is_done: true,
                });
            }
            return Ok(ToolCallParse::empty(content_delta));
        }

        if self.polled_detection_stream {
            let visible_text = match content_delta {
                Some(content_delta) => content_delta,
                None if has_external_reasoning => String::new(),
                None => raw_delta.to_string(),
            };
            let parse_text = parser_text.unwrap_or(&visible_text);
            if let Some(first_open) = parse_text.find(QWEN_TOOL_CALL_OPEN) {
                let out = self
                    .qwen_stream
                    .step(&parse_text[first_open..], &self.matcher, true)?;
                if self.qwen_stream.emitted_any() || self.qwen_stream.completed_calls() > 0 {
                    let v_open = visible_text
                        .find(QWEN_TOOL_CALL_OPEN)
                        .unwrap_or(visible_text.len());
                    let pre = if self.preamble_emitted {
                        ""
                    } else {
                        visible_text[..v_open].trim_start()
                    };
                    let trailing = if parser_text.is_some() {
                        if self.qwen_stream.has_open_block() {
                            String::new()
                        } else {
                            strip_delimited_segments(
                                &visible_text[v_open..],
                                QWEN_TOOL_CALL_OPEN,
                                QWEN_TOOL_CALL_CLOSE,
                            )
                        }
                    } else {
                        out.trailing_content.unwrap_or_default()
                    };
                    let mut combined = format!("{pre}{trailing}");
                    if !self.preamble_emitted {
                        combined = combined.trim_start().to_string();
                    }
                    let content = (!combined.is_empty()).then_some(combined);
                    return Ok(ToolCallParse {
                        content,
                        reasoning_content: None,
                        tool_calls: out.tool_calls,
                        tool_use_still_possible: false,
                        tool_use_is_done: self.qwen_stream.completed_calls() > 0,
                    });
                }
            }
            let mut parsed = self.parse_non_incremental(&visible_text, parser_text, is_done)?;
            if is_done && self.qwen_stream.completed_calls() > 0 {
                parsed.tool_use_is_done = true;
            }
            return Ok(parsed);
        }

        let visible_piece = match content_delta {
            Some(content_delta) => content_delta,
            None if has_external_reasoning && self.pending_text.is_empty() => {
                return Ok(ToolCallParse::empty(None));
            }
            None if has_external_reasoning => String::new(),
            None => raw_delta.to_string(),
        };

        let can_qwen_stream = self.matcher.supports_qwen_streaming()
            && (self.matcher.preferred_format() == Some(ToolCallFormat::Qwen)
                || (!self.pending_text.contains("<|tool_call>")
                    && !visible_piece.contains("<|tool_call>")));

        if can_qwen_stream {
            let hidden_suffix = parser_text.and_then(|p| p.strip_prefix(&visible_piece));
            self.pending_text.push_str(&visible_piece);
            let effective_owned = match (parser_text, hidden_suffix) {
                (Some(_), Some(suffix)) => Some(format!("{}{suffix}", self.pending_text)),
                (Some(p), None) => Some(p.to_string()),
                (None, _) => None,
            };
            let effective_text = effective_owned.as_deref().unwrap_or(&self.pending_text);

            if let Some(first_open) = effective_text.find(QWEN_TOOL_CALL_OPEN) {
                let pre_content = if !self.preamble_emitted {
                    self.preamble_emitted = true;
                    let v_open = self
                        .pending_text
                        .find(QWEN_TOOL_CALL_OPEN)
                        .unwrap_or(self.pending_text.len());
                    let pre = self.pending_text[..v_open].trim_start();
                    (!pre.is_empty()).then(|| pre.to_string())
                } else {
                    None
                };

                let out =
                    self.qwen_stream
                        .step(&effective_text[first_open..], &self.matcher, is_done)?;
                let turn_open = !is_done
                    && (self.qwen_stream.has_open_block()
                        || qwen_more_calls_possible(&effective_text[first_open..]));

                if !turn_open {
                    if !self.qwen_stream.emitted_any() && self.qwen_stream.completed_calls() == 0 {
                        if is_done
                            && self.qwen_stream.saw_unknown_tool()
                            && self.matcher.requires_tool_call()
                        {
                            return Err(candle_core::Error::msg(
                                "Tool choice was required but model called unknown tools.",
                            ));
                        }
                        let full_visible = std::mem::take(&mut self.pending_text);
                        return self.parse_non_incremental(
                            &full_visible,
                            effective_owned.as_deref(),
                            is_done,
                        );
                    }
                    let trailing = if parser_text.is_some() {
                        let v_open = self
                            .pending_text
                            .find(QWEN_TOOL_CALL_OPEN)
                            .unwrap_or(self.pending_text.len());
                        if self.qwen_stream.has_open_block() {
                            String::new()
                        } else {
                            strip_delimited_segments(
                                &self.pending_text[v_open..],
                                QWEN_TOOL_CALL_OPEN,
                                QWEN_TOOL_CALL_CLOSE,
                            )
                        }
                    } else {
                        out.trailing_content.unwrap_or_default()
                    };
                    let mut combined = String::new();
                    if let Some(pre) = pre_content {
                        combined.push_str(&pre);
                    }
                    combined.push_str(&trailing);
                    let content = (!combined.trim_start().is_empty()).then(|| {
                        if combined.starts_with(char::is_whitespace) {
                            combined.trim_start().to_string()
                        } else {
                            combined
                        }
                    });
                    return Ok(ToolCallParse {
                        content,
                        reasoning_content: None,
                        tool_calls: out.tool_calls,
                        tool_use_still_possible: false,
                        tool_use_is_done: self.qwen_stream.completed_calls() > 0,
                    });
                }

                return Ok(ToolCallParse {
                    content: pre_content,
                    reasoning_content: None,
                    tool_calls: out.tool_calls,
                    tool_use_still_possible: true,
                    tool_use_is_done: false,
                });
            }

            if !is_done && ends_with_opener_prefix(&self.pending_text) {
                let hold = trailing_prefix_len(&self.pending_text, QWEN_TOOL_CALL_OPEN);
                let safe_len = self.pending_text.len() - hold;
                let content = if safe_len > 0 {
                    let safe = self.pending_text[..safe_len].to_string();
                    self.pending_text.drain(..safe_len);
                    Some(safe)
                } else {
                    None
                };
                return Ok(ToolCallParse {
                    content,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_use_still_possible: true,
                    tool_use_is_done: false,
                });
            }

            let full_visible = std::mem::take(&mut self.pending_text);
            let mut parsed =
                self.parse_non_incremental(&full_visible, effective_owned.as_deref(), is_done)?;
            if is_done && self.qwen_stream.completed_calls() > 0 {
                parsed.tool_use_is_done = true;
            }
            return Ok(parsed);
        }

        self.parse_non_incremental(&visible_piece, parser_text, is_done)
    }

    fn parse_non_incremental(
        &self,
        visible_text: &str,
        parser_text: Option<&str>,
        is_done: bool,
    ) -> Result<ToolCallParse> {
        let parse_text = parser_text.unwrap_or(visible_text);
        let (tool_use_still_possible, _) = self.matcher.prefix_could_be_tool(parse_text)?;
        let (mut content, tool_calls) = match self.matcher.get_call_with_content(parse_text) {
            Ok(res) => res,
            // Master streams mid-turn before replicas finish; defer required-tool validation until is_done.
            Err(_) if !is_done => (Some(visible_text.to_string()), Vec::new()),
            Err(e) => return Err(candle_core::Error::msg(e)),
        };
        if parser_text.is_some() && tool_calls.is_empty() {
            content = self
                .matcher
                .get_call_with_content(visible_text)
                .map_or_else(
                    |e| {
                        if !is_done {
                            Ok(Some(visible_text.to_string()))
                        } else {
                            Err(candle_core::Error::msg(e))
                        }
                    },
                    |(c, _)| Ok(c),
                )?;
        }
        Ok(ToolCallParse {
            content,
            reasoning_content: None,
            tool_use_still_possible,
            tool_use_is_done: !tool_calls.is_empty(),
            tool_calls,
        })
    }

    pub(crate) fn finalize_for_response(
        &mut self,
        raw_text: &str,
        parsed_content: Option<String>,
        reasoning_content: Option<String>,
        parser_text: Option<&str>,
    ) -> Result<ToolCallParse> {
        if self.strategy.has_reasoning() {
            let tool_calls = self.strategy.finalize_tool_calls();
            if !tool_calls.is_empty() {
                self.obligation
                    .mark_satisfied(self.matcher.requires_tool_call());
            }
            return Ok(ToolCallParse {
                content: self.strategy.content(),
                reasoning_content: self.strategy.reasoning_content(),
                tool_use_still_possible: false,
                tool_use_is_done: !tool_calls.is_empty(),
                tool_calls,
            });
        }

        let visible_text = parsed_content.unwrap_or_else(|| raw_text.to_string());
        let parse_text = parser_text.unwrap_or(&visible_text);
        let (mut content, tool_calls) = self
            .matcher
            .get_call_with_content(parse_text)
            .map_err(candle_core::Error::msg)?;
        if parser_text.is_some() && tool_calls.is_empty() {
            content = self
                .matcher
                .get_call_with_content(&visible_text)
                .map_err(candle_core::Error::msg)?
                .0;
        }
        if !tool_calls.is_empty() {
            self.obligation
                .mark_satisfied(self.matcher.requires_tool_call());
        }
        Ok(ToolCallParse {
            content,
            reasoning_content,
            tool_use_still_possible: false,
            tool_use_is_done: !tool_calls.is_empty(),
            tool_calls,
        })
    }
}

pub(crate) fn required_tool_call_deadline_tokens(max_generation_len: usize) -> usize {
    (max_generation_len / REQUIRED_TOOL_CALL_DEADLINE_DIVISOR).clamp(
        REQUIRED_TOOL_CALL_DEADLINE_MIN_TOKENS,
        REQUIRED_TOOL_CALL_DEADLINE_MAX_TOKENS,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::NamedFunctionToolChoice;
    use crate::{Function, Tool, ToolType};
    use serde_json::json;

    fn tool(name: &str) -> Tool {
        Tool {
            tp: ToolType::Function,
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: None,
                strict: None,
            },
        }
    }

    fn lark(grammar: &TopLevelGrammar) -> &str {
        grammar.grammars[0].lark_grammar.as_ref().unwrap()
    }

    #[test]
    fn auto_text_prefix_tool_call_activates_continuation_grammar() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&tools), None).unwrap();

        let grammar = state
            .maybe_activate_continuation_grammar(Some("<tool_call>"))
            .unwrap();

        assert!(lark(&grammar).contains("json_call"));
        assert_eq!(grammar.grammars.len(), 2);
    }

    #[test]
    fn tool_call_choice_none_does_not_activate_continuation_grammar() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::None, Some(&tools), None).unwrap();

        assert!(state
            .maybe_activate_continuation_grammar(Some("<tool_call>"))
            .is_none());
    }

    #[test]
    fn atem_tool_call_choice_none_does_not_return_calls() {
        let tools = vec![tool("get_weather")];
        let mut state =
            ToolCallState::new(ToolChoice::None, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();
        state.observe_token(
            0,
            b" to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls><|eot|>",
        );

        let parsed = state.parse_streaming(None, "", None, false, true).unwrap();
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn required_tool_call_deadline_forces_text_grammar() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(&tools),
            Some(ToolCallFormat::Gemma4),
        )
        .unwrap();

        let grammar = state
            .maybe_force_required_grammar(2048, 8192, false)
            .unwrap();

        assert!(lark(&grammar).contains("start: <|tool_call> tool_call_body"));
    }

    #[test]
    fn required_harmony_tool_call_deadline_forces_native_grammar() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(&tools),
            Some(ToolCallFormat::Harmony),
        )
        .unwrap();

        let grammar = state
            .maybe_force_required_grammar(8192, 8192, true)
            .unwrap();

        assert!(lark(&grammar).contains("<|channel|>"));
        assert!(lark(&grammar).contains("commentary to=functions.get_weather "));
    }

    #[test]
    fn atem_strategy_separates_reasoning_content_and_tools() {
        let tools = vec![tool("get_weather")];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();
        let output = b" to=self<|message|>checking<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke></atem:function_calls><|eot|>";
        state.observe_token(0, output);

        assert_eq!(state.reasoning_delta().as_deref(), Some("checking"));
        let parsed = state.parse_streaming(None, "", None, false, true).unwrap();
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        assert_eq!(
            parsed.tool_calls[0].function.arguments,
            r#"{"city":"Paris"}"#
        );
    }

    #[test]
    fn atem_streaming_buffers_a_split_multibyte_character() {
        let mut state =
            ToolCallState::new(ToolChoice::Auto, None, Some(ToolCallFormat::Atem)).unwrap();
        state.observe_token(0, b" to=user<|message|>abc");
        assert_eq!(state.content_delta().as_deref(), Some("abc"));

        state.observe_token(0, &[0xc3]);
        assert_eq!(state.content_delta(), None);

        state.observe_token(0, &[0xa9]);
        assert_eq!(state.content_delta().as_deref(), Some("\u{e9}"));
        assert_eq!(state.content().as_deref(), Some("abc\u{e9}"));
    }

    #[test]
    fn atem_streaming_replaces_invalid_utf8_without_replacing_an_incomplete_tail() {
        let mut state =
            ToolCallState::new(ToolChoice::Auto, None, Some(ToolCallFormat::Atem)).unwrap();
        state.observe_token(0, b" to=user<|message|>abc\xff\xc3");
        assert_eq!(state.content_delta().as_deref(), Some("abc\u{fffd}"));

        state.observe_token(0, &[0xa9]);
        assert_eq!(state.content_delta().as_deref(), Some("\u{e9}"));
        assert_eq!(state.content().as_deref(), Some("abc\u{fffd}\u{e9}"));
    }

    #[test]
    fn atem_waits_for_turn_end_and_returns_parallel_calls() {
        let tools = vec![tool("get_weather"), tool("search")];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();
        let first = " to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls>";
        state.observe_token(0, first.as_bytes());

        assert_eq!(state.prefix_status(first).unwrap(), (false, true));
        assert!(!state.stops_after_complete_tool_call());

        state.observe_token(
            0,
            b"<|eom|><|start|>assistant to=search<|message|><atem:function_calls><atem:invoke name=\"search\"></atem:invoke></atem:function_calls><|eot|>",
        );
        let parsed = state.finalize_for_response("", None, None, None).unwrap();

        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        assert_eq!(parsed.tool_calls[1].function.name, "search");
    }

    #[test]
    fn atem_continuation_grammar_activates_once_per_wrapper() {
        let tools = vec![tool("get_weather"), tool("search")];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();
        state.observe_token(0, b" to=get_weather<|message|><atem:function_calls>");
        assert!(state.maybe_activate_continuation_grammar(None).is_some());
        state.mark_grammar_active(false);
        state.observe_token(
            0,
            b"<atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls>",
        );
        assert!(state.clear_active_grammar());
        assert!(state.maybe_activate_continuation_grammar(None).is_none());

        state.observe_token(
            0,
            b"<|eom|><|start|>assistant to=search<|message|><atem:function_calls>",
        );
        assert!(state.maybe_activate_continuation_grammar(None).is_some());
    }

    #[test]
    fn atem_named_choice_uses_native_required_grammar() {
        let tools = vec![tool("get_weather"), tool("search")];
        let choice = ToolChoice::NamedFunction(NamedFunctionToolChoice {
            tp: ToolType::Function,
            name: "search".to_string(),
        });
        let mut state =
            ToolCallState::new(choice, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();

        let grammar = state
            .maybe_force_required_grammar(8192, 8192, true)
            .unwrap();
        let lark = grammar.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(lark.contains("to=search"));
        assert!(!lark.contains("to=get_weather"));
    }

    #[test]
    fn completed_atem_grammar_satisfies_required_choice_before_eos() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(&tools),
            Some(ToolCallFormat::Atem),
        )
        .unwrap();
        state.mark_grammar_active(true);
        state.observe_token(
            0,
            b" to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls",
        );

        assert!(state.clear_active_grammar());
        assert!(!state.required_tool_call_unsatisfied());

        state.observe_token(0, b">");
        assert_eq!(
            state
                .finalize_for_response("", None, None, None)
                .unwrap()
                .tool_calls
                .len(),
            1
        );
    }

    #[test]
    fn forced_atem_call_closes_an_open_reasoning_message() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(&tools),
            Some(ToolCallFormat::Atem),
        )
        .unwrap();
        state.observe_token(0, b" to=self<|message|>still thinking");

        let grammar = state.maybe_force_required_grammar(0, 8192, true).unwrap();
        let lark = grammar.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(lark.contains(r#""<|eom|>" "<|start|>" "assistant to=get_weather""#));
    }

    #[test]
    fn forced_atem_call_reuses_an_emitted_assistant_boundary() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(&tools),
            Some(ToolCallFormat::Atem),
        )
        .unwrap();
        state.observe_token(0, b" to=self<|message|>done<|eom|><|start|>assistant");

        let grammar = state.maybe_force_required_grammar(0, 8192, true).unwrap();
        let lark = grammar.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(lark.contains(r#"" to=get_weather""#));
        assert!(!lark.contains(r#""<|start|>""#));
    }

    #[test]
    fn stop_token_under_required_tool_call_is_blocked() {
        let tools = vec![tool("get_weather")];
        let state = ToolCallState::new(ToolChoice::Required, Some(&tools), None).unwrap();

        assert!(state.is_stop_token_blocked(2, Some(&[2]), &[]));
        assert!(state.is_stop_token_blocked(9, None, &[9]));
    }

    #[test]
    fn grammar_completion_deactivates_tool_grammar_state() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&tools), None).unwrap();

        state.mark_grammar_active(false);

        assert!(state.clear_active_grammar());
        assert!(!state.clear_active_grammar());
    }

    #[test]
    fn completed_tool_call_satisfies_required_obligation() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Required, Some(&tools), None).unwrap();

        let calls = state
            .complete_if_tool_call(r#"{"name":"get_weather","parameters":{"city":"Paris"}}"#)
            .unwrap();

        assert_eq!(calls.len(), 1);
        assert!(!state.required_tool_call_unsatisfied());
    }

    #[test]
    fn named_tool_choice_narrows_allowed_tool_name_and_schema() {
        let tools = vec![tool("get_weather"), tool("search")];
        let choice = ToolChoice::NamedFunction(NamedFunctionToolChoice {
            tp: ToolType::Function,
            name: "search".to_string(),
        });
        let mut state = ToolCallState::new(choice, Some(&tools), None).unwrap();

        let grammar = state
            .maybe_force_required_grammar(8192, 8192, true)
            .unwrap();
        let schema = grammar.grammars[1].json_schema.as_ref().unwrap();
        let names = schema["properties"]["name"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect::<Vec<_>>();

        assert_eq!(names, vec!["search"]);
    }

    #[test]
    fn freeform_text_before_forced_text_tool_call_is_preserved() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Required, Some(&tools), None).unwrap();

        let parsed = state
            .finalize_for_response(
                r#"Before <tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#,
                None,
                None,
                None,
            )
            .unwrap();

        assert_eq!(parsed.content, Some("Before ".to_string()));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(
            parsed.tool_calls[0].function.arguments,
            json!({"city":"Paris"}).to_string()
        );
    }

    #[test]
    fn text_tool_strategy_parses_a_hidden_stop_delimiter_without_exposing_it() {
        let tools = vec![tool("get_weather")];
        let visible = r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}"#;
        let parser_text = format!("{visible}</tool_call>");

        let mut final_state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();
        let parsed = final_state
            .finalize_for_response(visible, None, None, Some(&parser_text))
            .unwrap();
        assert_eq!(parsed.content, None);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");

        let mut streaming_state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();
        let parsed = streaming_state
            .parse_streaming(
                Some(visible.to_string()),
                visible,
                Some(&parser_text),
                false,
                true,
            )
            .unwrap();
        assert_eq!(parsed.content, None);
        assert_eq!(parsed.tool_calls.len(), 1);
    }

    #[test]
    fn hidden_parser_text_is_not_returned_when_no_tool_call_matches() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&tools), None).unwrap();

        let parsed = state
            .finalize_for_response(
                "ordinary response",
                None,
                None,
                Some("ordinary response<STOP_BOUNDARY>"),
            )
            .unwrap();

        assert_eq!(parsed.content.as_deref(), Some("ordinary response"));
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn hunyuan_partial_prefix_activates_before_merged_array_token() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Auto,
            Some(&tools),
            Some(ToolCallFormat::Hunyuan),
        )
        .unwrap();

        let grammar = state
            .maybe_activate_continuation_grammar(Some("<tool_calls"))
            .expect("Hunyuan grammar must activate before the merged `>[` token");

        assert!(lark(&grammar).contains(r#"start: ">" @json_body "</tool_calls>""#));
    }

    fn tool_with_schema(name: &str, schema: serde_json::Value) -> Tool {
        Tool {
            tp: ToolType::Function,
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: Some(serde_json::from_value(schema).unwrap()),
                strict: None,
            },
        }
    }

    #[test]
    fn glm_xml_streams_incremental_deltas_and_disambiguates_angle_brackets() {
        let write_tool = tool_with_schema(
            "write_file",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["path", "content"]
            }),
        );
        let tools = vec![write_tool];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();

        let tokens = [
            "<tool_",
            "call>",
            "write_",
            "file",
            "<arg_",
            "key>",
            "path",
            "</arg_",
            "key>",
            "<arg_value>",
            "src/",
            "lib.rs",
            "</arg_",
            "value>",
            "<arg_key>",
            "content",
            "</arg_key>",
            "<arg_value>",
            "fn ok() -> bool {\n    1 <",
            " 2 && \"</arg",
            ">\" != \"\"\n}\n",
            "</arg_",
            "value>",
            "</tool_call>",
        ];

        let mut chunks = Vec::new();
        let mut first_chunk_step = None;
        let mut content_lt_flushed_step = None;
        let mut content_arg_tag_flushed_step = None;

        for (step, tok) in tokens.iter().enumerate() {
            let is_last = step + 1 == tokens.len();
            let parsed = state
                .parse_streaming(Some((*tok).to_string()), tok, None, false, is_last)
                .unwrap();
            assert_eq!(parsed.content, None, "step {step} leaked content");
            if !is_last {
                assert!(
                    !parsed.tool_use_is_done,
                    "step {step} prematurely marked tool_use_is_done"
                );
            } else {
                assert!(parsed.tool_use_is_done);
            }
            for tc in parsed.tool_calls {
                if first_chunk_step.is_none() {
                    first_chunk_step = Some(step);
                }
                if tc.function.arguments.contains("< 2") {
                    content_lt_flushed_step = Some(step);
                }
                if tc.function.arguments.contains("</arg>") {
                    content_arg_tag_flushed_step = Some(step);
                }
                chunks.push(tc);
            }
        }

        // Initial chunk arrives as soon as `<arg_key>` terminates `write_file` (step 5), well before `content`.
        assert_eq!(first_chunk_step, Some(5));
        assert!(
            chunks.len() >= 6,
            "expected multi-chunk incremental streaming, got {} chunks",
            chunks.len()
        );

        // `<` at end of step 18 flushes on step 19 (`" 2 && \"</arg"`), and `</arg` flushes on step 20 (`">..."`).
        assert_eq!(content_lt_flushed_step, Some(19));
        assert_eq!(content_arg_tag_flushed_step, Some(20));

        assert_eq!(chunks[0].index, 0);
        assert!(chunks[0].id.starts_with("call-"));
        assert_eq!(chunks[0].function.name, "write_file");
        let first_wire = serde_json::to_value(&chunks[0]).unwrap();
        assert_eq!(first_wire["type"], "function");
        assert_eq!(first_wire["function"]["name"], "write_file");

        for cont in &chunks[1..] {
            assert_eq!(cont.index, 0);
            assert!(cont.id.is_empty());
            assert!(cont.function.name.is_empty());
            let wire = serde_json::to_value(cont).unwrap();
            assert!(wire.get("id").is_none());
            assert!(wire.get("type").is_none());
            assert!(wire["function"].get("name").is_none());
        }

        let concatenated_args: String = chunks
            .iter()
            .map(|c| c.function.arguments.as_str())
            .collect();
        assert!(!concatenated_args.contains("</arg_value>"));
        let parsed_args: serde_json::Value = serde_json::from_str(&concatenated_args).unwrap();
        let expected_content = "fn ok() -> bool {\n    1 < 2 && \"</arg>\" != \"\"\n}\n";
        assert_eq!(
            parsed_args,
            json!({
                "path": "src/lib.rs",
                "content": expected_content,
            })
        );

        // Non-streaming finalize_for_response produces identical JSON arguments.
        let full_raw = tokens.concat();
        let mut non_stream_state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();
        let finalized = non_stream_state
            .finalize_for_response(&full_raw, None, None, None)
            .unwrap();
        assert_eq!(finalized.tool_calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&finalized.tool_calls[0].function.arguments)
                .unwrap(),
            parsed_args
        );
    }

    #[test]
    fn glm_xml_streams_literal_arg_value_close_tag_inside_code() {
        let write_tool = tool_with_schema(
            "write_file",
            json!({
                "type": "object",
                "properties": {
                    "content": { "type": "string" }
                }
            }),
        );
        let tools = vec![write_tool];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();

        let tokens = [
            "<tool_call>write_file<arg_key>content</arg_key><arg_value>",
            "const CLOSE: &str = \"</arg_value>",
            "\";\n",
            "</arg_value>",
            "</tool_call>",
        ];

        let mut args = String::new();
        for (idx, tok) in tokens.iter().enumerate() {
            let parsed = state
                .parse_streaming(
                    Some((*tok).to_string()),
                    tok,
                    None,
                    false,
                    idx + 1 == tokens.len(),
                )
                .unwrap();
            for tc in parsed.tool_calls {
                args.push_str(&tc.function.arguments);
            }
        }

        let value: serde_json::Value = serde_json::from_str(&args).unwrap();
        assert_eq!(value["content"], "const CLOSE: &str = \"</arg_value>\";\n");
    }

    #[test]
    fn glm_xml_coerces_non_string_schema_types_matching_finalize() {
        let edit_tool = tool_with_schema(
            "edit_range",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": ["string", "null"] },
                    "start_line": { "type": "integer" },
                    "overwrite": { "type": "boolean" },
                    "tags": { "type": "array" },
                    "limit": { "anyOf": [{ "type": "integer" }, { "type": "null" }] },
                    "note": { "type": "string" }
                }
            }),
        );
        let tools = vec![edit_tool];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();

        let tokens = [
            "<tool_call>edit_range",
            "<arg_key>path</arg_key><arg_value>src/main.rs</arg_value>",
            "<arg_key>start_line</arg_key><arg_value>4",
            "2</arg_value>",
            "<arg_key>overwrite</arg_key><arg_value>true</arg_value>",
            "<arg_key>tags</arg_key><arg_value>[\"a\", \"b\"]</arg_value>",
            "<arg_key>limit</arg_key><arg_value>100</arg_value>",
            "<arg_key>note</arg_key><arg_value>nu",
            "ll</arg_value>",
            "</tool_call>",
        ];

        let mut args = String::new();
        for (idx, tok) in tokens.iter().enumerate() {
            let parsed = state
                .parse_streaming(
                    Some((*tok).to_string()),
                    tok,
                    None,
                    false,
                    idx + 1 == tokens.len(),
                )
                .unwrap();
            for tc in parsed.tool_calls {
                args.push_str(&tc.function.arguments);
            }
        }

        let streamed_val: serde_json::Value = serde_json::from_str(&args).unwrap();
        assert_eq!(
            streamed_val,
            json!({
                "path": "src/main.rs",
                "start_line": 42,
                "overwrite": true,
                "tags": ["a", "b"],
                "limit": 100,
                "note": null
            })
        );

        let full_raw = tokens.concat();
        let mut final_state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();
        let finalized = final_state
            .finalize_for_response(&full_raw, None, None, None)
            .unwrap();
        let finalized_val: serde_json::Value =
            serde_json::from_str(&finalized.tool_calls[0].function.arguments).unwrap();
        assert_eq!(streamed_val, finalized_val);
    }

    #[test]
    fn sampler_poll_loop_handles_hidden_stop_and_parallel_calls_without_duplication() {
        let write_tool = tool_with_schema(
            "write_file",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                }
            }),
        );
        let status_tool = tool("git_status");
        let tools = vec![write_tool, status_tool];

        // Case 1: Hidden stop `</tool_call>` appended on final step via `parser_text`.
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();
        let pieces = [
            "<tool_call>",
            "write_file",
            "<arg_key>path</arg_key><arg_value>a.rs</arg_value>",
            "<arg_key>content</arg_key><arg_value>let x = 1;",
            "</arg_value>",
        ];
        let mut buffer = String::new();
        let mut collected = Vec::new();
        for piece in pieces {
            buffer.push_str(piece);
            let (still_possible, done) = state.prefix_status(&buffer).unwrap();
            assert!(still_possible && !done);
            let polled = state.poll_streaming_tool_calls(&buffer, true).unwrap();
            assert!(!polled.tool_use_is_done);
            collected.extend(polled.tool_calls);
        }
        assert!(!collected.is_empty());

        let parser_text = format!("{buffer}</tool_call>");
        let final_parsed = state
            .parse_streaming(
                Some(buffer.clone()),
                &buffer,
                Some(&parser_text),
                true,
                true,
            )
            .unwrap();
        assert!(final_parsed.tool_use_is_done);
        assert_eq!(final_parsed.content, None);
        collected.extend(final_parsed.tool_calls);

        assert_eq!(collected[0].function.name, "write_file");
        assert!(collected[1..].iter().all(|c| c.function.name.is_empty()));
        let full_args: String = collected
            .iter()
            .map(|c| c.function.arguments.as_str())
            .collect();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&full_args).unwrap(),
            json!({ "path": "a.rs", "content": "let x = 1;" })
        );

        // Case 2: Pre-tool preamble + split `<tool_` opener + two parallel `<tool_call>` blocks + EOS.
        let mut parallel_state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();
        let stream_tokens = [
            "Checking repo. ",
            "<tool_",
            "call>write_file<arg_key>path</arg_key><arg_value>b.rs</arg_value></tool_call>",
            "\n<tool_call>git_status</tool_call>",
        ];
        let mut unemitted = String::new();
        let mut visible_out = String::new();
        let mut by_index: std::collections::BTreeMap<usize, (String, String, String)> =
            std::collections::BTreeMap::new();

        for tok in stream_tokens {
            unemitted.push_str(tok);
            let (still_possible, done) = parallel_state.prefix_status(&unemitted).unwrap();
            if !still_possible || done {
                let delta = std::mem::take(&mut unemitted);
                let parsed = parallel_state
                    .parse_streaming(Some(delta.clone()), &delta, None, false, false)
                    .unwrap();
                if let Some(c) = parsed.content {
                    visible_out.push_str(&c);
                }
                assert!(parsed.tool_calls.is_empty());
            } else {
                let polled = parallel_state
                    .poll_streaming_tool_calls(&unemitted, false)
                    .unwrap();
                if let Some(c) = polled.content {
                    visible_out.push_str(&c);
                }
                for tc in polled.tool_calls {
                    let entry = by_index.entry(tc.index).or_default();
                    entry.0.push_str(&tc.id);
                    entry.1.push_str(&tc.function.name);
                    entry.2.push_str(&tc.function.arguments);
                }
            }
        }

        let eos_parsed = parallel_state
            .parse_streaming(Some(unemitted.clone()), &unemitted, None, false, true)
            .unwrap();
        assert!(eos_parsed.tool_use_is_done);
        if let Some(c) = eos_parsed.content {
            visible_out.push_str(&c);
        }
        for tc in eos_parsed.tool_calls {
            let entry = by_index.entry(tc.index).or_default();
            entry.0.push_str(&tc.id);
            entry.1.push_str(&tc.function.name);
            entry.2.push_str(&tc.function.arguments);
        }

        assert_eq!(visible_out, "Checking repo. ");
        assert_eq!(by_index.len(), 2);
        assert_eq!(by_index[&0].1, "write_file");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&by_index[&0].2).unwrap(),
            json!({ "path": "b.rs" })
        );
        assert_eq!(by_index[&1].1, "git_status");
        assert_eq!(by_index[&1].2, "{}");
        assert_ne!(by_index[&0].0, by_index[&1].0);
    }

    #[test]
    fn canonical_json_streams_incrementally_and_broken_json_falls_back_cleanly() {
        let tools = vec![tool("write_file")];

        let mut json_state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();
        let json_tokens = [
            "<tool_call>{\"name\":\"write_file\",\"arguments\":{",
            "\"path\":\"src/main.rs\",",
            "\"content\":\"fn f() { let s = \\\"}\\\"; }\"",
            "}}</tool_call>",
        ];
        let mut chunks = Vec::new();
        for (idx, tok) in json_tokens.iter().enumerate() {
            let parsed = json_state
                .parse_streaming(
                    Some((*tok).to_string()),
                    tok,
                    None,
                    false,
                    idx + 1 == json_tokens.len(),
                )
                .unwrap();
            chunks.extend(parsed.tool_calls);
        }
        assert!(chunks.len() >= 3);
        assert_eq!(chunks[0].function.name, "write_file");
        assert!(chunks[1..].iter().all(|c| c.function.name.is_empty()));
        let combined: String = chunks
            .iter()
            .map(|c| c.function.arguments.as_str())
            .collect();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&combined).unwrap(),
            json!({
                "path": "src/main.rs",
                "content": "fn f() { let s = \"}\"; }"
            })
        );

        // Broken stringified JSON defers to `fix_broken_json` on `</tool_call>` with zero double-emission.
        let mut broken_state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();
        let broken_tokens = [
            r#"<tool_call>{"name":"write_file","arguments":"{"path":"x.rs"}"}"#,
            "</tool_call>",
            "",
        ];
        let mut broken_calls = Vec::new();
        for (idx, tok) in broken_tokens.iter().enumerate() {
            let parsed = broken_state
                .parse_streaming(
                    Some((*tok).to_string()),
                    tok,
                    None,
                    false,
                    idx + 1 == broken_tokens.len(),
                )
                .unwrap();
            broken_calls.extend(parsed.tool_calls);
        }
        assert_eq!(broken_calls.len(), 1);
        assert_eq!(broken_calls[0].function.name, "write_file");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&broken_calls[0].function.arguments).unwrap(),
            json!({ "path": "x.rs" })
        );
    }

    #[test]
    fn mid_call_length_truncation_keeps_length_finish_without_leaking_xml() {
        let tools = vec![tool("write_file")];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();

        let partial = "<tool_call>write_file<arg_key>content</arg_key><arg_value>partial code";
        let polled = state.poll_streaming_tool_calls(partial, false).unwrap();
        assert_eq!(polled.tool_calls.len(), 1);
        assert_eq!(polled.tool_calls[0].function.name, "write_file");

        let truncated = state
            .parse_streaming(Some(partial.to_string()), partial, None, false, true)
            .unwrap();
        assert!(!truncated.tool_use_is_done);
        assert_eq!(truncated.content, None);
    }
}
