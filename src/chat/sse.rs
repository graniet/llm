use std::pin::Pin;

use bytes::Bytes;
use futures::stream::{Stream, StreamExt};

use crate::error::LLMError;

#[cfg_attr(
    not(any(feature = "anthropic", feature = "xai", feature = "vertex_ai")),
    allow(dead_code)
)]
const SSE_DELIMITER: &str = "\n\n";

#[cfg_attr(
    not(any(feature = "anthropic", feature = "xai", feature = "vertex_ai")),
    allow(dead_code)
)]
pub(crate) fn create_sse_stream<F>(
    response: reqwest::Response,
    parser: F,
) -> Pin<Box<dyn Stream<Item = Result<String, LLMError>> + Send>>
where
    F: Fn(&str) -> Result<Option<String>, LLMError> + Send + 'static,
{
    let stream = response
        .bytes_stream()
        .scan(SseState::default(), move |state, chunk| {
            let results = handle_chunk(state, chunk, &parser);
            async move { Some(results) }
        })
        .flat_map(futures::stream::iter);

    Box::pin(stream)
}

/// Like [`create_sse_stream`], for providers that stream newline-delimited JSON (Ollama):
/// records are separated by a single `\n`, never by the blank line SSE uses, so every
/// complete line is handed to `parser` as it arrives.
#[cfg_attr(not(feature = "ollama"), allow(dead_code))]
pub(crate) fn create_ndjson_stream<F>(
    response: reqwest::Response,
    parser: F,
) -> Pin<Box<dyn Stream<Item = Result<String, LLMError>> + Send>>
where
    F: Fn(&str) -> Result<Option<String>, LLMError> + Send + 'static,
{
    let stream = response
        .bytes_stream()
        .scan(SseLineBuffer::default(), move |lines, chunk| {
            let results = match chunk {
                Ok(bytes) => lines
                    .push(&bytes)
                    .into_iter()
                    .filter(|line| !line.trim().is_empty())
                    .filter_map(|line| parser(&line).transpose())
                    .collect(),
                Err(err) => vec![Err(LLMError::HttpError(err.to_string()))],
            };
            async move { Some(results) }
        })
        .flat_map(futures::stream::iter);

    Box::pin(stream)
}

#[cfg_attr(
    not(any(feature = "anthropic", feature = "xai", feature = "vertex_ai")),
    allow(dead_code)
)]
#[derive(Default)]
struct SseState {
    buffer: String,
    utf8_buffer: Vec<u8>,
}

#[cfg_attr(
    not(any(feature = "anthropic", feature = "xai", feature = "vertex_ai")),
    allow(dead_code)
)]
fn handle_chunk<F>(
    state: &mut SseState,
    chunk: Result<Bytes, reqwest::Error>,
    parser: &F,
) -> Vec<Result<String, LLMError>>
where
    F: Fn(&str) -> Result<Option<String>, LLMError>,
{
    let bytes = match chunk {
        Ok(bytes) => bytes,
        Err(err) => return vec![Err(LLMError::HttpError(err.to_string()))],
    };

    state.push_bytes(&bytes);
    state.drain_events(parser)
}

#[cfg_attr(
    not(any(feature = "anthropic", feature = "xai", feature = "vertex_ai")),
    allow(dead_code)
)]
impl SseState {
    fn push_bytes(&mut self, bytes: &[u8]) {
        self.utf8_buffer.extend_from_slice(bytes);
        match std::str::from_utf8(&self.utf8_buffer) {
            Ok(text) => {
                self.buffer.push_str(text);
                self.utf8_buffer.clear();
            }
            Err(err) => self.consume_valid_prefix(err.valid_up_to()),
        }
    }

    fn consume_valid_prefix(&mut self, valid_up_to: usize) {
        if valid_up_to == 0 {
            return;
        }

        let valid = String::from_utf8_lossy(&self.utf8_buffer[..valid_up_to]);
        self.buffer.push_str(&valid);
        self.utf8_buffer.drain(..valid_up_to);
    }

    fn drain_events<F>(&mut self, parser: &F) -> Vec<Result<String, LLMError>>
    where
        F: Fn(&str) -> Result<Option<String>, LLMError>,
    {
        let mut results = Vec::new();
        while let Some(event) = self.next_event() {
            match parser(&event) {
                Ok(Some(content)) => results.push(Ok(content)),
                Ok(None) => {}
                Err(err) => results.push(Err(err)),
            }
        }
        results
    }

    fn next_event(&mut self) -> Option<String> {
        let pos = self.buffer.find(SSE_DELIMITER)?;
        let end = pos + SSE_DELIMITER.len();
        let event = self.buffer[..end].to_string();
        self.buffer.drain(..end);
        Some(event)
    }
}

/// Splits a byte stream into complete SSE lines.
///
/// A network read can end anywhere, including inside a line (`da` | `ta: {...}`)
/// or a multi-byte UTF-8 character. Splitting each read on its own line breaks
/// such a line into two broken ones, and the event they carried is
/// dropped. This keeps the unterminated tail until the read that completes it.
#[derive(Default)]
pub(crate) struct SseLineBuffer {
    pending: Vec<u8>,
}

impl SseLineBuffer {
    /// Appends `bytes` and returns every line it completed, without its
    /// `\n` / `\r\n` terminator. An empty string is an event boundary.
    pub(crate) fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.pending.extend_from_slice(bytes);
        let Some(last_newline) = self.pending.iter().rposition(|b| *b == b'\n') else {
            return Vec::new();
        };
        let complete: Vec<u8> = self.pending.drain(..=last_newline).collect();
        complete[..complete.len() - 1]
            .split(|b| *b == b'\n')
            .map(|line| {
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                String::from_utf8_lossy(line).into_owned()
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "sse_tests.rs"]
mod tests;
