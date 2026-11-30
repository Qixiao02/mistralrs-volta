/// The type of a tool call (currently only function calls).
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(eq, eq_int))]
#[cfg_attr(feature = "pyo3_macros", pyo3(get_all))]
#[derive(Clone, Debug, serde::Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallType {
    Function,
}

impl std::fmt::Display for ToolCallType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToolCallType::Function => write!(f, "function"),
        }
    }
}

use mistralrs_mcp::CalledFunction;

#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass)]
#[cfg_attr(feature = "pyo3_macros", pyo3(get_all))]
#[derive(Clone, Debug)]
pub struct ToolCallResponse {
    pub index: usize,
    pub id: String,
    pub tp: ToolCallType,
    pub function: CalledFunction,
}

impl serde::Serialize for ToolCallResponse {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        #[derive(serde::Serialize)]
        struct WireCalledFunction<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            name: Option<&'a str>,
            arguments: &'a str,
        }

        // OpenAI SSE continuation deltas omit id, type, and function.name so clients only append arguments.
        let is_continuation = self.id.is_empty() && self.function.name.is_empty();
        let field_count = if is_continuation {
            2
        } else if self.id.is_empty() {
            3
        } else {
            4
        };
        let mut state = serializer.serialize_struct("ToolCallResponse", field_count)?;
        state.serialize_field("index", &self.index)?;
        if !self.id.is_empty() {
            state.serialize_field("id", &self.id)?;
        }
        if !is_continuation {
            state.serialize_field("type", &self.tp)?;
        }
        state.serialize_field(
            "function",
            &WireCalledFunction {
                name: (!self.function.name.is_empty()).then_some(self.function.name.as_str()),
                arguments: &self.function.arguments,
            },
        )?;
        state.end()
    }
}

impl ToolCallResponse {
    pub fn merge_deltas(acc: &mut Vec<Self>, deltas: &[Self]) {
        for delta in deltas {
            if let Some(existing) = acc.iter_mut().find(|c| c.index == delta.index) {
                if existing.id.is_empty() && !delta.id.is_empty() {
                    existing.id = delta.id.clone();
                }
                if existing.function.name.is_empty() && !delta.function.name.is_empty() {
                    existing.function.name = delta.function.name.clone();
                } else if !delta.function.name.is_empty() {
                    existing.function.name.push_str(&delta.function.name);
                }
                existing
                    .function
                    .arguments
                    .push_str(&delta.function.arguments);
            } else {
                acc.push(delta.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn serializes_index_field() {
        let resp = ToolCallResponse {
            index: 0,
            id: "call-1".to_string(),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: "foo".to_string(),
                arguments: "{}".to_string(),
            },
        };

        let value = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            value,
            json!({
                "index": 0,
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "foo",
                    "arguments": "{}"
                }
            })
        );
    }

    #[test]
    fn continuation_delta_omits_id_type_and_empty_name() {
        let resp = ToolCallResponse {
            index: 0,
            id: String::new(),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: String::new(),
                arguments: r#""path":"src/lib.rs""#.to_string(),
            },
        };

        let value = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            value,
            json!({
                "index": 0,
                "function": {
                    "arguments": r#""path":"src/lib.rs""#
                }
            })
        );
    }
}
