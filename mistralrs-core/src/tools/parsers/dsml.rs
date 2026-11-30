//! DeepSeek-V4.1 DSML tool call parser.
//!
//! A call block is the opener, one invoke per call and the closer, with U+FF5C around DSML in every tag:
//! `<DSML calls>`, `<DSML invoke name="NAME">`, `<DSML parameter name="KEY" string="true|false">VALUE</DSML parameter>`,
//! `</DSML invoke>`, `</DSML calls>`. `string="true"` values are verbatim text, `string="false"` values are JSON.

use candle_core::Result;
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use serde::Serialize;
use serde_json::{json, Map, Value};

use super::ToolFormatParser;
use crate::Tool;

/// The tag token, a special token in the vocabulary.
pub(crate) const DSML_TOKEN: &str = "\u{ff5c}DSML\u{ff5c}";
pub(crate) const CALLS_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} calls>";
/// The model writes the opener after a blank line.
pub(crate) const CALLS_BLOCK_START: &str = "\n\n<\u{ff5c}DSML\u{ff5c} calls>";
const CALLS_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} calls>";
const INVOKE_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} invoke name=\"";
const INVOKE_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} invoke>";
const PARAM_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} parameter name=\"";
const PARAM_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} parameter>";
const PARAM_STRING_ATTR: &str = "\" string=\"";
const STRING_TRUE: &str = "true";
const STRING_FALSE: &str = "false";
const TAG_END: &str = "\">";

pub struct DsmlParser;

#[derive(Serialize)]
struct DsmlToolCall {
    name: String,
    parameters: Value,
}

impl ToolFormatParser for DsmlParser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.contains(CALLS_OPEN)
    }

    fn format(&self) -> super::ToolCallFormat {
        super::ToolCallFormat::Dsml
    }

    fn tool_call_grammar(&self, tools: &[Tool], _text: &str) -> TopLevelGrammar {
        dsml_grammar(tools, false)
    }

    fn required_tool_call_grammar(&self, tools: &[Tool]) -> TopLevelGrammar {
        dsml_grammar(tools, true)
    }

    fn parse(&self, message: &str) -> Result<Option<String>> {
        match parse_dsml_calls(message) {
            Some(calls) => Ok(Some(
                serde_json::to_string(&calls).map_err(candle_core::Error::msg)?,
            )),
            None => Ok(None),
        }
    }
}

/// Everything before the call block, minus the blank line the model puts in front of it.
pub(crate) fn strip_dsml_calls(message: &str) -> String {
    let Some(open) = message.find(CALLS_OPEN) else {
        return message.to_string();
    };
    let head = &message[..open];
    head.strip_suffix("\n\n").unwrap_or(head).to_string()
}

/// True when the text ends inside what could still become the call block opener.
pub(crate) fn ends_with_opener_prefix(text: &str) -> bool {
    [CALLS_BLOCK_START, CALLS_OPEN].iter().any(|opener| {
        (1..opener.len())
            .filter(|len| opener.is_char_boundary(*len))
            .any(|len| text.ends_with(&opener[..len]))
    })
}

/// Calls of the first complete block; `None` while the block is open or malformed.
fn parse_dsml_calls(message: &str) -> Option<Vec<DsmlToolCall>> {
    let start = message.find(CALLS_OPEN)?;
    let mut rest = &message[start + CALLS_OPEN.len()..];
    let mut calls = Vec::new();
    loop {
        rest = rest.trim_start();
        if rest.starts_with(CALLS_CLOSE) {
            return (!calls.is_empty()).then_some(calls);
        }
        let (name, mut body) = rest.strip_prefix(INVOKE_OPEN)?.split_once(TAG_END)?;
        let mut arguments = Map::new();
        loop {
            body = body.trim_start();
            if let Some(after) = body.strip_prefix(INVOKE_CLOSE) {
                rest = after;
                break;
            }
            let (key, after) = body
                .strip_prefix(PARAM_OPEN)?
                .split_once(PARAM_STRING_ATTR)?;
            let (is_string, after) = after.split_once(TAG_END)?;
            let (raw, after) = after.split_once(PARAM_CLOSE)?;
            let value = match is_string {
                STRING_TRUE => Value::String(raw.to_string()),
                STRING_FALSE => {
                    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
                }
                _ => return None,
            };
            if arguments.insert(key.to_string(), value).is_some() {
                return None;
            }
            body = after;
        }
        calls.push(DsmlToolCall {
            name: name.to_string(),
            parameters: Value::Object(arguments),
        });
    }
}

fn lark_string(value: &str) -> String {
    let escaped = value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    format!("\"{escaped}\"")
}

/// Quoted so that `specialize_required_tool_call_grammar` can swap it for the token id.
fn token_marker() -> String {
    lark_string(DSML_TOKEN)
}

fn is_string_schema(property: &Value) -> Option<bool> {
    match property.get("type") {
        Some(Value::String(kind)) => Some(kind == "string"),
        _ => None,
    }
}

fn self_contained(schema: &Value) -> bool {
    !schema.to_string().contains("$ref")
}

struct DsmlRules {
    rules: Vec<String>,
    subgrammars: Vec<GrammarWithLexer>,
    needs_any_json: bool,
}

// A tag token is only accepted once the lexer has settled on the terminal before it, so no terminal may be a proper
// prefix of another one that can be pending at the same point: newlines are never part of a closer, and the `<` that
// opens a closer is the same terminal as the `<` that opens the next element.
impl DsmlRules {
    /// A parameter after its `<`: the tag token, its attributes, the value and the closer.
    fn parameter(
        &mut self,
        name: &str,
        tool_idx: usize,
        prop_idx: usize,
        property: &Value,
    ) -> String {
        let rule = format!("dsml_arg_{tool_idx}_{prop_idx}");
        let tok = token_marker();
        let attr = lark_string(&format!(
            "{PARAM_STRING_ATTR_PREFIX}{name}{PARAM_STRING_ATTR}"
        ));
        let close = format!("\"</\" {tok} \" parameter>\"");
        let text = format!(
            "{} dsml_text",
            lark_string(&format!("{STRING_TRUE}{TAG_END}"))
        );
        let json = |rules: &mut Self, schema: Option<&Value>| {
            let flag = lark_string(&format!("{STRING_FALSE}{TAG_END}"));
            match schema.filter(|schema| self_contained(schema)) {
                Some(schema) => {
                    let sub = format!("json_{tool_idx}_{prop_idx}");
                    rules.subgrammars.push(GrammarWithLexer {
                        name: Some(sub.clone()),
                        json_schema: Some(schema.clone()),
                        ..Default::default()
                    });
                    format!("{flag} @{sub}")
                }
                None => {
                    rules.needs_any_json = true;
                    format!("{flag} @json_any")
                }
            }
        };
        let value = match is_string_schema(property) {
            Some(true) => text,
            Some(false) => json(self, Some(property)),
            None => format!("({text} | {})", json(self, None)),
        };
        self.rules
            .push(format!("{rule}: {tok} {attr} {value} {close}"));
        rule
    }

    /// Everything after the invoke opener: a blank line, or parameters (each after its `<`, any order, one newline
    /// after each), then the invoke closer.
    fn arguments(&mut self, tool_idx: usize, tool: &Tool) -> String {
        let rule = format!("dsml_args_{tool_idx}");
        let tok = token_marker();
        let properties = tool
            .function
            .parameters
            .as_ref()
            .and_then(|parameters| parameters.get("properties"))
            .and_then(Value::as_object);
        let Some(properties) = properties else {
            self.rules.push(format!("{rule}: dsml_generic_args"));
            return rule;
        };
        let mut names = properties.keys().cloned().collect::<Vec<_>>();
        names.sort();
        let alternatives = names
            .iter()
            .enumerate()
            .map(|(prop_idx, name)| self.parameter(name, tool_idx, prop_idx, &properties[name]))
            .collect::<Vec<_>>()
            .join(" | ");
        let blank = format!("\"\\n\" \"</\" {tok} \" invoke>\"");
        if alternatives.is_empty() {
            self.rules.push(format!("{rule}: {blank}"));
        } else {
            let list = format!("dsml_plist_{tool_idx}");
            self.rules.push(format!("{rule}: {blank} | \"<\" {list}"));
            self.rules.push(format!(
                "{list}: ({alternatives}) \"\\n\" \"<\" ({list} | \"/\" {tok} \" invoke>\")"
            ));
        }
        rule
    }
}

const PARAM_STRING_ATTR_PREFIX: &str = " parameter name=\"";

fn dsml_grammar(tools: &[Tool], include_opener: bool) -> TopLevelGrammar {
    let tok = token_marker();
    let mut state = DsmlRules {
        rules: Vec::new(),
        subgrammars: Vec::new(),
        needs_any_json: false,
    };
    let mut branches = Vec::new();
    for (tool_idx, tool) in tools.iter().enumerate() {
        let args = state.arguments(tool_idx, tool);
        let open = lark_string(&format!(" invoke name=\"{}\">\n", tool.function.name));
        let branch = format!("dsml_tool_{tool_idx}");
        state.rules.push(format!("{branch}: {tok} {open} {args}"));
        branches.push(branch);
    }
    if branches.is_empty() {
        branches.push("dsml_generic_call".to_string());
    }
    let generic_needed = tools.iter().any(|tool| {
        tool.function
            .parameters
            .as_ref()
            .and_then(|parameters| parameters.get("properties"))
            .and_then(Value::as_object)
            .is_none()
    }) || tools.is_empty();
    let start = if include_opener {
        format!("start: \"\\n\\n\"? \"<\" {tok} \" calls>\\n\" \"<\" dsml_calls")
    } else {
        "start: \"<\" dsml_calls".to_string()
    };
    let mut lark = vec![
        start,
        format!("dsml_calls: dsml_call \"\\n\" \"<\" (dsml_calls | \"/\" {tok} \" calls>\")"),
        format!("dsml_call: {}", branches.join(" | ")),
    ];
    lark.append(&mut state.rules);
    if generic_needed {
        state.needs_any_json = true;
        lark.push(generic_rules(&tok));
    }
    lark.push(text_rules());

    let mut grammars = vec![GrammarWithLexer::from_lark(lark.join("\n"))];
    grammars.append(&mut state.subgrammars);
    if state.needs_any_json {
        grammars.push(GrammarWithLexer {
            name: Some("json_any".to_string()),
            json_schema: Some(json!({})),
            ..Default::default()
        });
    }
    TopLevelGrammar {
        grammars,
        max_tokens: None,
    }
}

fn generic_rules(tok: &str) -> String {
    let open = lark_string(PARAM_STRING_ATTR_PREFIX);
    let attr = lark_string(PARAM_STRING_ATTR);
    let true_flag = lark_string(&format!("{STRING_TRUE}{TAG_END}"));
    let false_flag = lark_string(&format!("{STRING_FALSE}{TAG_END}"));
    format!(
        "dsml_generic_call: {tok} \" invoke name=\\\"\" /[A-Za-z_][A-Za-z0-9_:.-]*/ \"\\\">\\n\" dsml_generic_args\n\
         dsml_generic_args: \"\\n\" \"</\" {tok} \" invoke>\" | \"<\" dsml_generic_plist\n\
         dsml_generic_plist: dsml_generic_arg \"\\n\" \"<\" (dsml_generic_plist | \"/\" {tok} \" invoke>\")\n\
         dsml_generic_arg: {tok} {open} /[A-Za-z_][A-Za-z0-9_]*/ {attr} ({true_flag} dsml_text | {false_flag} @json_any) \"</\" {tok} \" parameter>\""
    )
}

// A `<` may appear in a value unless it opens the closing tag, which continues with the tag token.
fn text_rules() -> String {
    "dsml_text: (dsml_text_chars | dsml_text_lt)*\n\
     dsml_text_chars: /[^<]+/\n\
     dsml_text_lt: \"<\" /[^\\/]/ | \"</\" /(?s:.)/"
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::parsers::specialize_required_tool_call_grammar;
    use mistralrs_mcp::{Function, ToolType};
    use std::{collections::HashMap, sync::Arc};

    const EOS_TEXT: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
    const GOLDEN: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/deepseek41/dsml_golden.json"
    );

    fn tool(name: &str, parameters: Option<Value>) -> Tool {
        Tool {
            tp: ToolType::Function,
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: parameters
                    .map(|value| serde_json::from_value::<HashMap<String, Value>>(value).unwrap()),
                strict: None,
            },
        }
    }

    fn call_block(name: &str, parameters: &[(&str, bool, &str)]) -> String {
        let params = parameters
            .iter()
            .map(|(key, is_string, value)| {
                format!(
                    "{PARAM_OPEN}{key}{PARAM_STRING_ATTR}{is_string}{TAG_END}{value}{PARAM_CLOSE}"
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        format!("{CALLS_BLOCK_START}\n{INVOKE_OPEN}{name}{TAG_END}\n{params}\n{INVOKE_CLOSE}\n{CALLS_CLOSE}")
    }

    fn parsed(message: &str) -> Value {
        serde_json::from_str(&DsmlParser.parse(message).unwrap().unwrap()).unwrap()
    }

    #[test]
    fn parses_strings_and_json_values() {
        let text = call_block(
            "get_weather",
            &[
                ("city", true, "Paris"),
                ("days", false, "3"),
                ("opts", false, "{\"a\": [1, null]}"),
                ("note", true, "5"),
            ],
        );
        let value = parsed(&text);
        assert_eq!(value[0]["name"], "get_weather");
        let args = &value[0]["parameters"];
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 3);
        assert_eq!(args["opts"]["a"][1], Value::Null);
        assert_eq!(args["note"], "5");
    }

    #[test]
    fn string_values_stay_verbatim() {
        let text = call_block("f", &[("code", true, "  a < b\n\n</x>\n  ")]);
        assert_eq!(
            parsed(&text)[0]["parameters"]["code"],
            "  a < b\n\n</x>\n  "
        );
    }

    #[test]
    fn parses_parallel_calls_and_empty_arguments() {
        let first = call_block("a", &[("x", false, "1")]);
        let second = format!("{INVOKE_OPEN}b{TAG_END}\n\n{INVOKE_CLOSE}\n{CALLS_CLOSE}");
        let text = first.replace(&format!("\n{CALLS_CLOSE}"), &format!("\n{second}"));
        let value = parsed(&text);
        assert_eq!(value.as_array().unwrap().len(), 2);
        assert_eq!(value[1]["name"], "b");
        assert_eq!(value[1]["parameters"], json!({}));
    }

    #[test]
    fn open_or_malformed_blocks_are_not_calls() {
        let complete = call_block("f", &[("x", true, "1")]);
        let open = complete.trim_end_matches(CALLS_CLOSE);
        assert!(DsmlParser.parse(open).unwrap().is_none());
        assert!(DsmlParser.parse("no calls here").unwrap().is_none());
        let duplicate = call_block("f", &[("x", true, "1"), ("x", true, "2")]);
        assert!(DsmlParser.parse(&duplicate).unwrap().is_none());
        let bad_flag = complete.replace("string=\"true\"", "string=\"maybe\"");
        assert!(DsmlParser.parse(&bad_flag).unwrap().is_none());
        let empty = format!("{CALLS_OPEN}\n{CALLS_CLOSE}");
        assert!(DsmlParser.parse(&empty).unwrap().is_none());
    }

    #[test]
    fn invalid_json_for_a_non_string_stays_text() {
        let text = call_block("f", &[("n", false, "not json")]);
        assert_eq!(parsed(&text)[0]["parameters"]["n"], "not json");
    }

    #[test]
    fn content_is_what_precedes_the_block() {
        let text = format!("Let me check.{}", call_block("f", &[("x", true, "1")]));
        assert_eq!(strip_dsml_calls(&text), "Let me check.");
        assert_eq!(strip_dsml_calls("plain"), "plain");
        assert_eq!(strip_dsml_calls(&call_block("f", &[("x", true, "1")])), "");
    }

    #[test]
    fn opener_prefixes_are_recognized() {
        for text in [
            "a\n",
            "a\n\n",
            "a\n\n<",
            "a\n\n<\u{ff5c}DSML\u{ff5c}",
            "<",
            "<\u{ff5c}DSML\u{ff5c} call",
        ] {
            assert!(ends_with_opener_prefix(text), "{text:?}");
        }
        for text in [
            "a",
            "a<b",
            "a\n\nb",
            "a\n\n<\u{ff5c}DSML\u{ff5c} calls>x",
            "",
        ] {
            assert!(!ends_with_opener_prefix(text), "{text:?}");
        }
    }

    #[derive(serde::Deserialize)]
    struct GoldenCall {
        function: GoldenFunction,
    }

    #[derive(serde::Deserialize)]
    struct GoldenFunction {
        name: String,
        arguments: String,
    }

    #[derive(serde::Deserialize)]
    struct GoldenParsed {
        content: String,
        reasoning_content: String,
        tool_calls: Vec<GoldenCall>,
    }

    #[derive(serde::Deserialize)]
    struct GoldenCase {
        name: String,
        thinking_mode: String,
        text: String,
        parsed: Option<GoldenParsed>,
    }

    fn golden_cases() -> Vec<GoldenCase> {
        let text =
            std::fs::read_to_string(GOLDEN).expect("dsml_golden.json is part of the repository");
        serde_json::from_str(&text).unwrap()
    }

    /// Splits a golden completion the way the engine does: reasoning parser first, then the tool parser.
    fn split_completion(case: &GoldenCase) -> (String, String) {
        let mut context = if case.thinking_mode == "thinking" {
            crate::reasoning_parsers::TagReasoningContext::new_in_think_block()
        } else {
            crate::reasoning_parsers::TagReasoningContext::new_think_tags()
        }
        .with_implicit_close_marker(CALLS_BLOCK_START);
        context.process_bytes(case.text.as_bytes());
        context.finalize();
        let content = context.content().unwrap_or_default();
        let content = content
            .strip_suffix(EOS_TEXT)
            .unwrap_or(&content)
            .to_string();
        (context.reasoning_content().unwrap_or_default(), content)
    }

    #[test]
    fn matches_the_official_parser_on_the_golden_cases() {
        let cases = golden_cases();
        let mut compared = 0;
        for case in &cases {
            let Some(official) = &case.parsed else {
                continue;
            };
            compared += 1;
            let (reasoning, content) = split_completion(case);
            assert_eq!(
                reasoning, official.reasoning_content,
                "{} reasoning",
                case.name
            );
            assert_eq!(
                strip_dsml_calls(&content),
                official.content,
                "{} content",
                case.name
            );
            let ours = DsmlParser.parse(&content).unwrap();
            if official.tool_calls.is_empty() {
                assert!(ours.is_none(), "{} found calls in plain text", case.name);
                continue;
            }
            let ours: Vec<Value> = serde_json::from_str(&ours.expect(&case.name)).unwrap();
            assert_eq!(ours.len(), official.tool_calls.len(), "{}", case.name);
            for (got, want) in ours.iter().zip(&official.tool_calls) {
                assert_eq!(got["name"], want.function.name, "{}", case.name);
                let want_args: Value = serde_json::from_str(&want.function.arguments).unwrap();
                assert_eq!(got["parameters"], want_args, "{}", case.name);
            }
        }
        assert!(
            compared >= 40,
            "golden file should carry the official results, got {compared}"
        );
    }

    /// Replays the sampler loop: undelivered text is held while it could still be a call.
    fn stream(text: &str, chunk_chars: usize, tools: &[Tool]) -> (String, Vec<Value>) {
        use crate::tools::{ToolCallFormat, ToolCallState, ToolChoice};

        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(tools), Some(ToolCallFormat::Dsml)).unwrap();
        let chars = text.chars().collect::<Vec<_>>();
        let (mut content, mut calls, mut buffer) = (String::new(), Vec::new(), String::new());
        'tokens: for chunk in chars.chunks(chunk_chars) {
            buffer.extend(chunk);
            let (still_possible, done) = state.prefix_status(&buffer).unwrap();
            if done {
                let parsed = state
                    .parse_streaming(Some(buffer.clone()), &buffer, None, false, false)
                    .unwrap();
                content.push_str(&parsed.content.unwrap_or_default());
                calls.extend(parsed.tool_calls.into_iter().map(|call| {
                    json!({"name": call.function.name, "arguments": call.function.arguments})
                }));
                buffer.clear();
                break 'tokens;
            }
            if !still_possible {
                content.push_str(&std::mem::take(&mut buffer));
            }
        }
        content.push_str(&buffer);
        (content, calls)
    }

    #[test]
    fn streaming_matches_the_whole_text_for_any_chunking() {
        let tools = [tool("get_weather", None), tool("b", None)];
        let call = call_block(
            "get_weather",
            &[("city", true, "Par<is"), ("days", false, "3")],
        );
        let text = format!("Let me <check>.{call}");
        for chunk in [1, 2, 3, 5, 8, 1000] {
            let (content, calls) = stream(&text, chunk, &tools);
            assert_eq!(content, "Let me <check>.", "chunk {chunk}");
            assert_eq!(calls.len(), 1, "chunk {chunk}");
            assert_eq!(calls[0]["name"], "get_weather");
            let args: Value =
                serde_json::from_str(calls[0]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(args, json!({"city": "Par<is", "days": 3}));
        }
        for plain in [
            "Hello\n\nWorld",
            "a < b and c > d\n",
            "x<\u{ff5c}DSML\u{ff5c}y\n\n<",
        ] {
            for chunk in [1, 3, 1000] {
                let (content, calls) = stream(plain, chunk, &tools);
                assert_eq!(content, plain, "{plain:?} chunk {chunk}");
                assert!(calls.is_empty());
            }
        }
    }

    #[test]
    fn tool_choice_none_never_returns_calls() {
        use crate::tools::{ToolCallingMatcher, ToolChoice};

        let tools = [tool("f", None)];
        let text = call_block("f", &[("x", true, "1")]);
        let matcher = ToolCallingMatcher::new(ToolChoice::None, Some(&tools)).unwrap();
        let (content, calls) = matcher.get_call_with_content(&text).unwrap();
        assert!(calls.is_empty());
        assert_eq!(content.as_deref(), Some(text.as_str()));
        assert_eq!(matcher.prefix_could_be_tool(&text).unwrap(), (false, false));
    }

    #[test]
    fn schema_types_do_not_rewrite_string_values() {
        use crate::tools::{ToolCallingMatcher, ToolChoice};

        let schema = json!({"type": "object", "properties": {"n": {"type": "integer"}, "s": {"type": "integer"}}});
        let tools = [tool("f", Some(schema))];
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools)).unwrap();
        let text = call_block("f", &[("n", false, "5"), ("s", true, "7")]);
        let (_, calls) = matcher.get_call_with_content(&text).unwrap();
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args, json!({"n": 5, "s": "7"}));
    }

    #[test]
    fn unknown_tools_are_dropped_and_required_choice_complains() {
        use crate::tools::{ToolCallingMatcher, ToolChoice};

        let tools = [tool("f", None)];
        let text = call_block("other", &[("x", true, "1")]);
        let auto = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools)).unwrap();
        assert!(auto.get_call_with_content(&text).unwrap().1.is_empty());
        let required = ToolCallingMatcher::new(ToolChoice::Required, Some(&tools)).unwrap();
        assert!(required.get_call_with_content(&text).is_err());
        assert!(required.get_call_with_content("just text").is_err());
    }

    fn lark(grammar: &TopLevelGrammar) -> &str {
        grammar.grammars[0].lark_grammar.as_ref().unwrap()
    }

    #[test]
    fn grammar_names_tools_and_types_parameters() {
        let schema = json!({
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "any": {}},
            "required": ["city"]
        });
        let grammar = DsmlParser
            .required_tool_call_grammar(&[tool("get_weather", Some(schema)), tool("ping", None)]);
        let text = lark(&grammar);
        assert!(text.starts_with("start: \"\\n\\n\"?"));
        assert!(text.contains("invoke name=\\\"get_weather\\\">\\n\""));
        assert!(
            text.contains("name=\\\"city\\\" string=\\\"\"") || text.contains("name=\\\"city\\\"")
        );
        assert!(text.contains("dsml_generic_args"));
        let names = grammar
            .grammars
            .iter()
            .filter_map(|g| g.name.as_deref())
            .collect::<Vec<_>>();
        assert!(names.contains(&"json_0_2") && names.contains(&"json_any"));
        let continuation = DsmlParser.tool_call_grammar(&[tool("ping", None)], "");
        assert!(lark(&continuation).starts_with("start: \"<\" dsml_calls"));
    }

    struct ByteEnv {
        trie: toktrie::TokTrie,
    }

    impl toktrie::TokenizerEnv for ByteEnv {
        fn tok_trie(&self) -> &toktrie::TokTrie {
            &self.trie
        }

        fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<toktrie::TokenId> {
            self.trie.greedy_tokenize(bytes)
        }

        fn tokenize_is_canonical(&self) -> bool {
            false
        }
    }

    /// All 256 bytes, eos, and the DSML tag token as a special token.
    fn dsml_trie() -> toktrie::TokTrie {
        let mut tokens = (0_u8..=255).map(|byte| vec![byte]).collect::<Vec<_>>();
        let eos = u32::try_from(tokens.len()).unwrap();
        for special in ["<eos>", DSML_TOKEN] {
            let mut bytes = vec![toktrie::TokTrie::SPECIAL_TOKEN_MARKER];
            bytes.extend_from_slice(special.as_bytes());
            tokens.push(bytes);
        }
        let vocab_size = u32::try_from(tokens.len()).unwrap();
        toktrie::TokTrie::from(&toktrie::TokRxInfo::new(vocab_size, eos), &tokens)
    }

    /// The model writes the tag token as one token and everything else as bytes.
    fn tokens_for(trie: &toktrie::TokTrie, text: &str) -> Vec<toktrie::TokenId> {
        let tag = trie.get_special_token(DSML_TOKEN).unwrap();
        let mut out = Vec::new();
        for (idx, piece) in text.split(DSML_TOKEN).enumerate() {
            if idx > 0 {
                out.push(tag);
            }
            out.extend(trie.greedy_tokenize(piece.as_bytes()));
        }
        out
    }

    /// The text the grammar accepted before it rejected `text`, or `None` when it takes all of it and is complete.
    fn rejected_after(grammar: &TopLevelGrammar, text: &str) -> Option<String> {
        let trie = dsml_trie();
        let mut grammar = grammar.clone();
        specialize_required_tool_call_grammar(&mut grammar, &trie);
        let env: toktrie::TokEnv = Arc::new(ByteEnv { trie: trie.clone() });
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let parser = factory.create_parser(grammar).unwrap();
        let mut matcher = llguidance::Matcher::new(Ok(parser));
        let mut consumed = Vec::new();
        for token in tokens_for(&trie, text) {
            if !matcher.compute_mask().unwrap().is_allowed(token) {
                return Some(String::from_utf8_lossy(&consumed).into_owned());
            }
            matcher.consume_token(token).unwrap();
            consumed.extend(trie.decode(&[token]));
        }
        // A finished block leaves nothing to extend, so the mask is no longer available
        if matcher.is_stopped() || matcher.is_accepting().unwrap_or(false) {
            None
        } else {
            Some(format!("{text} (the block is not finished)"))
        }
    }

    fn accepts(grammar: &TopLevelGrammar, text: &str) -> bool {
        rejected_after(grammar, text).is_none()
    }

    #[test]
    fn required_grammar_accepts_official_blocks_and_rejects_others() {
        let schema = json!({
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"]
        });
        let grammar = DsmlParser
            .required_tool_call_grammar(&[tool("get_weather", Some(schema)), tool("ping", None)]);
        let good = call_block(
            "get_weather",
            &[("city", true, "Par</is <b>"), ("days", false, "3")],
        );
        assert_eq!(rejected_after(&grammar, &good), None);
        assert!(accepts(&grammar, &good[2..]), "the blank line is optional");
        let empty_args = call_block("ping", &[]);
        assert!(accepts(&grammar, &empty_args));
        let parallel = good.replace(
            &format!("\n{CALLS_CLOSE}"),
            &format!("\n{}", &empty_args[CALLS_BLOCK_START.len() + 1..]),
        );
        assert!(accepts(&grammar, &parallel));
        assert!(!accepts(&grammar, &call_block("nope", &[])));
        assert!(!accepts(
            &grammar,
            &call_block("get_weather", &[("days", true, "3")])
        ));
        assert!(!accepts(
            &grammar,
            &call_block("get_weather", &[("days", false, "\"x\"")])
        ));
    }
}
