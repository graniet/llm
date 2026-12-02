use std::{collections::HashMap, pin::Pin};

use bytes::Bytes;
use futures::stream::{Stream, StreamExt};

use crate::{
    chat::{finish_reason_of, StreamResponse, Usage},
    error::LLMError,
};

use super::events::{extract_payload, parse_event, ResponsesEvent as Event, StreamEnd, ToolState};
use super::response_helpers::{
    stream_response_finish, stream_response_text, stream_response_tool_call, stream_response_usage,
    tool_call_from_state, tool_call_with_arguments,
};
use super::sse::SseEventBuffer;

pub(crate) fn create_responses_stream_responses(
    response: reqwest::Response,
    normalize_response: bool,
) -> Pin<Box<dyn Stream<Item = Result<StreamResponse, LLMError>> + Send>> {
    let end = StreamEnd::default();
    let cut_off = end.clone();
    let upstream = Box::pin(response.bytes_stream());
    let stream = futures::stream::unfold(
        (
            ResponsesStreamResponseParser::new(normalize_response, end),
            upstream,
        ),
        |(mut parser, mut upstream)| async move {
            if parser.finished {
                return None;
            }
            let chunk = upstream.next().await?;
            let results = parser.handle_chunk(chunk);
            Some((results, (parser, upstream)))
        },
    )
    .flat_map(futures::stream::iter)
    .chain(futures::stream::iter(
        std::iter::from_fn(move || cut_off.missing().map(Err)).take(1),
    ));
    Box::pin(stream)
}

struct ResponsesStreamResponseParser {
    sse_buffer: SseEventBuffer,
    results: Vec<Result<StreamResponse, LLMError>>,
    tool_states: HashMap<String, ToolState>,
    normalize_response: bool,
    end: StreamEnd,
    finished: bool,
}

impl ResponsesStreamResponseParser {
    fn new(normalize_response: bool, end: StreamEnd) -> Self {
        Self {
            end,
            finished: false,
            sse_buffer: SseEventBuffer::new(),
            results: Vec::new(),
            tool_states: HashMap::new(),
            normalize_response,
        }
    }

    fn handle_chunk(
        &mut self,
        chunk: Result<Bytes, reqwest::Error>,
    ) -> Vec<Result<StreamResponse, LLMError>> {
        match chunk {
            Ok(bytes) => self.handle_bytes(&bytes),
            Err(err) => {
                self.end.reached();
                vec![Err(LLMError::HttpError(err.to_string()))]
            }
        }
    }

    fn handle_bytes(&mut self, bytes: &[u8]) -> Vec<Result<StreamResponse, LLMError>> {
        self.sse_buffer.push_bytes(bytes);
        for event in self.sse_buffer.drain_events() {
            self.parse_event(&event);
        }
        self.results.drain(..).collect()
    }

    fn parse_event(&mut self, event: &str) {
        if self.finished {
            return;
        }
        let payload = match extract_payload(event) {
            Some(payload) => payload,
            None => return,
        };
        match parse_event(&payload) {
            Ok(Some(event)) => self.handle_event(event),
            Ok(None) => {}
            Err(err) => {
                self.end.reached();
                self.results.push(Err(err));
            }
        }
    }

    fn handle_event(&mut self, event: Event) {
        if self.finished {
            return;
        }
        if event.is_terminal() {
            self.finished = true;
            self.end.reached();
        }
        match event {
            Event::OutputTextDelta { delta } => self.handle_output_text(delta),
            Event::FunctionCallAdded {
                item_id,
                call_id,
                name,
                output_index,
            } => self.handle_function_call_added(item_id, call_id, name, output_index),
            Event::FunctionCallDelta {
                item_id,
                delta,
                output_index,
            } => self.handle_function_call_delta(item_id, delta, output_index),
            Event::FunctionCallDone {
                item_id,
                arguments,
                output_index,
            } => self.handle_function_call_done(item_id, arguments, output_index),
            Event::OutputItemDone {
                item_id, complete, ..
            } => self.handle_output_item_done(&item_id, complete),
            Event::ResponseCompleted { usage } => self.handle_response_completed(usage),
            Event::ResponseIncomplete { stop_reason, usage } => {
                self.handle_response_incomplete(&stop_reason, usage)
            }
            Event::ResponseFailed { message } => self.handle_response_failed(message),
        }
    }

    /// The text streamed so far stands, and the last choice says why it
    /// stopped early. A call still open was cut off midway: it is dropped.
    fn handle_response_incomplete(&mut self, stop_reason: &str, usage: Option<Usage>) {
        self.tool_states.clear();
        self.results
            .push(Ok(stream_response_finish(finish_reason_of(stop_reason))));
        if let Some(usage) = usage {
            self.results.push(Ok(stream_response_usage(usage)));
        }
    }

    /// A failed response is an error, never an answer: half-built tool calls
    /// are dropped, not handed on as if they were whole.
    fn handle_response_failed(&mut self, message: String) {
        self.tool_states.clear();
        self.results.push(Err(LLMError::ProviderError(format!(
            "Responses stream failed: {message}"
        ))));
    }

    fn handle_output_text(&mut self, delta: String) {
        self.results.push(Ok(stream_response_text(delta)));
    }

    fn handle_function_call_added(
        &mut self,
        item_id: String,
        call_id: String,
        name: String,
        output_index: usize,
    ) {
        let state = ToolState {
            call_id,
            name,
            arguments: String::new(),
            output_index,
        };
        if !self.normalize_response {
            self.results
                .push(Ok(stream_response_tool_call(tool_call_from_state(&state))));
        }
        self.tool_states.insert(item_id, state);
    }

    fn handle_function_call_delta(&mut self, item_id: String, delta: String, _output_index: usize) {
        if let Some(state) = self.tool_states.get_mut(&item_id) {
            state.arguments.push_str(&delta);
            if !self.normalize_response {
                self.results
                    .push(Ok(stream_response_tool_call(tool_call_with_arguments(
                        state, &delta,
                    ))));
            }
        }
    }

    fn handle_function_call_done(
        &mut self,
        item_id: String,
        arguments: String,
        _output_index: usize,
    ) {
        if let Some(mut state) = self.tool_states.remove(&item_id) {
            if !arguments.is_empty() {
                state.arguments = arguments;
            }
            if self.normalize_response {
                self.results
                    .push(Ok(stream_response_tool_call(tool_call_with_arguments(
                        &state,
                        &state.arguments,
                    ))));
            }
        }
    }

    fn handle_output_item_done(&mut self, item_id: &str, complete: bool) {
        if self.normalize_response && complete {
            self.finish_tool_call(item_id);
        } else {
            self.tool_states.remove(item_id);
        }
    }

    fn handle_response_completed(&mut self, usage: Option<Usage>) {
        if self.normalize_response {
            self.finish_all_tool_calls();
        } else {
            self.tool_states.clear();
        }
        if let Some(usage) = usage {
            self.results.push(Ok(stream_response_usage(usage)));
        }
    }

    fn finish_tool_call(&mut self, item_id: &str) {
        if let Some(state) = self.tool_states.remove(item_id) {
            self.results
                .push(Ok(stream_response_tool_call(tool_call_with_arguments(
                    &state,
                    &state.arguments,
                ))));
        }
    }

    fn finish_all_tool_calls(&mut self) {
        for (_, state) in self.tool_states.drain() {
            self.results
                .push(Ok(stream_response_tool_call(tool_call_with_arguments(
                    &state,
                    &state.arguments,
                ))));
        }
    }
}

#[cfg(test)]
mod tests;
