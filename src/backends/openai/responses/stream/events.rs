use serde_json::Value;

use crate::chat::Usage;
use crate::error::LLMError;

const DONE_EVENT: &str = "[DONE]";

#[derive(Clone, Debug)]
pub(super) struct ToolState {
    pub(super) call_id: String,
    pub(super) name: String,
    pub(super) arguments: String,
    pub(super) output_index: usize,
}

impl ResponsesEvent {
    /// Whether the event ends the response. The first one is the outcome;
    /// what a provider sends after it (a trailing `[DONE]`) is not a second.
    pub(super) fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::ResponseCompleted { .. }
                | Self::ResponseIncomplete { .. }
                | Self::ResponseFailed { .. }
        )
    }
}

pub(super) enum ResponsesEvent {
    OutputTextDelta {
        delta: String,
    },
    FunctionCallAdded {
        item_id: String,
        call_id: String,
        name: String,
        output_index: usize,
    },
    FunctionCallDelta {
        item_id: String,
        delta: String,
        output_index: usize,
    },
    FunctionCallDone {
        item_id: String,
        arguments: String,
        output_index: usize,
    },
    OutputItemDone {
        item_id: String,
        output_index: usize,
        /// False for an item the provider ended as `incomplete`: its
        /// arguments stop midway and are no call to make.
        complete: bool,
    },
    ResponseCompleted {
        usage: Option<Usage>,
    },
    /// The response ended early (`response.incomplete`): what was streamed
    /// stands, but it is not the whole answer.
    ResponseIncomplete {
        /// Why, as a stop reason `finish_reason_of` knows.
        stop_reason: String,
        usage: Option<Usage>,
    },
    /// The response failed (`response.failed`, or an `error` event).
    ResponseFailed {
        message: String,
    },
}

/// Whether a stream reached an end the provider named: completed,
/// incomplete or failed, or an error already handed on. A stream that just
/// stops was cut off, and what it carried is not a whole answer.
#[derive(Clone, Default)]
pub(super) struct StreamEnd(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl StreamEnd {
    pub(super) fn reached(&self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// The error for a stream that stopped without one, `None` otherwise.
    pub(super) fn missing(&self) -> Option<LLMError> {
        if self.0.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        Some(LLMError::ProviderError(
            "Responses stream ended before the response completed".to_string(),
        ))
    }
}

pub(super) fn extract_payload(buffer: &str) -> Option<String> {
    let mut payload = String::new();
    for line in buffer.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == DONE_EVENT {
                return Some(DONE_EVENT.to_string());
            }
            payload.push_str(data);
        }
    }
    if payload.is_empty() {
        None
    } else {
        Some(payload)
    }
}

pub(super) fn parse_event(payload: &str) -> Result<Option<ResponsesEvent>, LLMError> {
    if payload == DONE_EVENT {
        return Ok(Some(ResponsesEvent::ResponseCompleted { usage: None }));
    }
    let value: Value = serde_json::from_str(payload)?;
    match event_type(&value) {
        Some("response.output_text.delta") => parse_output_text_delta(&value),
        Some("response.output_item.added") => parse_function_call_added(&value),
        Some("response.function_call_arguments.delta") => parse_function_call_delta(&value),
        Some("response.function_call_arguments.done") => parse_function_call_done(&value),
        Some("response.output_item.done") => parse_output_item_done(&value),
        Some("response.completed") => parse_response_completed(&value),
        Some("response.incomplete") => parse_response_incomplete(&value),
        Some("response.failed") => Ok(Some(parse_response_failed(&value))),
        Some("error") => Ok(Some(parse_error(&value))),
        _ => Ok(None),
    }
}

fn event_type(value: &Value) -> Option<&str> {
    value.get("type").and_then(|v| v.as_str())
}

fn parse_output_text_delta(value: &Value) -> Result<Option<ResponsesEvent>, LLMError> {
    let delta = value
        .get("delta")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if delta.is_empty() {
        Ok(None)
    } else {
        Ok(Some(ResponsesEvent::OutputTextDelta { delta }))
    }
}

fn parse_function_call_added(value: &Value) -> Result<Option<ResponsesEvent>, LLMError> {
    let item = match value.get("item") {
        Some(item) => item,
        None => return Ok(None),
    };
    if item.get("type").and_then(|v| v.as_str()) != Some("function_call") {
        return Ok(None);
    }
    let item_id = string_field(item, "id")?;
    let call_id = string_field(item, "call_id")?;
    let name = string_field(item, "name")?;
    Ok(Some(ResponsesEvent::FunctionCallAdded {
        item_id,
        call_id,
        name,
        output_index: output_index(value),
    }))
}

fn parse_function_call_delta(value: &Value) -> Result<Option<ResponsesEvent>, LLMError> {
    let item_id = string_field(value, "item_id")?;
    let delta = string_field(value, "delta")?;
    Ok(Some(ResponsesEvent::FunctionCallDelta {
        item_id,
        delta,
        output_index: output_index(value),
    }))
}

fn parse_function_call_done(value: &Value) -> Result<Option<ResponsesEvent>, LLMError> {
    let item_id = string_field(value, "item_id")?;
    let arguments = string_field(value, "arguments")?;
    Ok(Some(ResponsesEvent::FunctionCallDone {
        item_id,
        arguments,
        output_index: output_index(value),
    }))
}

fn parse_output_item_done(value: &Value) -> Result<Option<ResponsesEvent>, LLMError> {
    let item = match value.get("item") {
        Some(item) => item,
        None => return Ok(None),
    };
    if item.get("type").and_then(|v| v.as_str()) != Some("function_call") {
        return Ok(None);
    }
    let item_id = string_field(item, "id")?;
    let complete = item.get("status").and_then(|v| v.as_str()) != Some(ITEM_INCOMPLETE);
    Ok(Some(ResponsesEvent::OutputItemDone {
        item_id,
        output_index: output_index(value),
        complete,
    }))
}

fn parse_response_completed(value: &Value) -> Result<Option<ResponsesEvent>, LLMError> {
    let usage = value
        .get("response")
        .and_then(|resp| resp.get("usage"))
        .map(|usage| serde_json::from_value::<Usage>(usage.clone()))
        .transpose()?;
    Ok(Some(ResponsesEvent::ResponseCompleted { usage }))
}

const ITEM_INCOMPLETE: &str = "incomplete";
const INCOMPLETE_MAX_OUTPUT_TOKENS: &str = "max_output_tokens";
const INCOMPLETE_CONTENT_FILTER: &str = "content_filter";
const UNKNOWN_FAILURE: &str = "the provider gave no reason";

fn parse_response_incomplete(value: &Value) -> Result<Option<ResponsesEvent>, LLMError> {
    let response = value.get("response");
    let reason = response
        .and_then(|resp| resp.get("incomplete_details"))
        .and_then(|details| details.get("reason"))
        .and_then(|reason| reason.as_str())
        .unwrap_or(INCOMPLETE_MAX_OUTPUT_TOKENS);
    let stop_reason = match reason {
        INCOMPLETE_MAX_OUTPUT_TOKENS => "max_tokens",
        INCOMPLETE_CONTENT_FILTER => "content_filtered",
        other => other,
    };
    let usage = response
        .and_then(|resp| resp.get("usage"))
        .filter(|usage| !usage.is_null())
        .map(|usage| serde_json::from_value::<Usage>(usage.clone()))
        .transpose()?;
    Ok(Some(ResponsesEvent::ResponseIncomplete {
        stop_reason: stop_reason.to_string(),
        usage,
    }))
}

fn parse_response_failed(value: &Value) -> ResponsesEvent {
    let error = value.get("response").and_then(|resp| resp.get("error"));
    ResponsesEvent::ResponseFailed {
        message: failure_message(error),
    }
}

/// A stream-level `error` event carries its code and message at the top.
fn parse_error(value: &Value) -> ResponsesEvent {
    ResponsesEvent::ResponseFailed {
        message: failure_message(Some(value)),
    }
}

fn failure_message(error: Option<&Value>) -> String {
    let field = |key: &str| {
        error
            .and_then(|error| error.get(key))
            .and_then(|v| v.as_str())
            .filter(|text| !text.is_empty())
    };
    match (field("code"), field("message")) {
        (Some(code), Some(message)) => format!("{code}: {message}"),
        (Some(text), None) | (None, Some(text)) => text.to_string(),
        (None, None) => UNKNOWN_FAILURE.to_string(),
    }
}

fn string_field(value: &Value, key: &str) -> Result<String, LLMError> {
    value
        .get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| LLMError::ResponseFormatError {
            message: format!("Missing {key} in responses event"),
            raw_response: value.to_string(),
        })
}

pub(super) fn output_index(value: &Value) -> usize {
    value
        .get("output_index")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize
}
