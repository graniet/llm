use super::*;
use crate::chat::StreamChunk;
use bytes::Bytes;
use futures::stream::StreamExt;

#[tokio::test]
async fn responses_stream_chunks_emits_text_and_done() {
    let text_event = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n";
    let done_event = "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n";
    let data = format!("{text_event}{done_event}");

    let chunks: Vec<Result<Bytes, reqwest::Error>> = vec![Ok(Bytes::from(data))];
    let response = create_mock_response(chunks);
    let mut stream = create_responses_stream_chunks(response);

    let mut results = Vec::new();
    while let Some(result) = stream.next().await {
        results.push(result.unwrap());
    }

    assert_eq!(results.len(), 2);
    assert!(matches!(&results[0], StreamChunk::Text(text) if text == "Hello"));
    assert!(matches!(&results[1], StreamChunk::Done { stop_reason } if stop_reason == "end_turn"));
}

#[tokio::test]
async fn responses_stream_chunks_emits_tool_use_flow() {
    let added = "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"get_weather\",\"arguments\":\"\"}}\n\n";
    let delta = "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":0,\"delta\":\"{\\\"city\\\":\\\"Paris\\\"\"}\n\n";
    let done = "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_1\",\"output_index\":0,\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}\n\n";
    let completed = "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n";
    let payload = format!("{added}{delta}{done}{completed}");
    let split = added.len() + 10;

    let chunks: Vec<Result<Bytes, reqwest::Error>> = vec![
        Ok(Bytes::from(payload[..split].to_string())),
        Ok(Bytes::from(payload[split..].to_string())),
    ];
    let response = create_mock_response(chunks);
    let mut stream = create_responses_stream_chunks(response);

    let mut results = Vec::new();
    while let Some(result) = stream.next().await {
        results.push(result.unwrap());
    }

    assert!(
        matches!(&results[0], StreamChunk::ToolUseStart { id, name, .. } if id == "call_1" && name == "get_weather")
    );
    assert!(
        matches!(&results[1], StreamChunk::ToolUseInputDelta { partial_json, .. } if partial_json.contains("Paris"))
    );
    assert!(
        matches!(&results[2], StreamChunk::ToolUseComplete { tool_call, .. } if tool_call.function.arguments == "{\"city\":\"Paris\"}")
    );
    assert!(matches!(&results[3], StreamChunk::Done { stop_reason } if stop_reason == "tool_use"));
}

#[tokio::test]
async fn responses_stream_chunks_fail_on_a_failed_response() {
    let text = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hel\"}\n\n";
    let failed = "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"server_error\",\"message\":\"The model failed\"}}}\n\n";
    let chunks: Vec<Result<Bytes, reqwest::Error>> =
        vec![Ok(Bytes::from(format!("{text}{failed}")))];
    let results: Vec<_> = create_responses_stream_chunks(create_mock_response(chunks))
        .collect()
        .await;

    assert_eq!(results.len(), 2);
    assert!(matches!(&results[0], Ok(StreamChunk::Text(text)) if text == "Hel"));
    assert!(results[1].is_err());
}

#[tokio::test]
async fn responses_stream_chunks_end_an_incomplete_response_with_its_reason() {
    let incomplete = "data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n\n";
    let chunks: Vec<Result<Bytes, reqwest::Error>> = vec![Ok(Bytes::from(incomplete))];
    let results: Vec<_> = create_responses_stream_chunks(create_mock_response(chunks))
        .collect()
        .await;

    assert_eq!(results.len(), 1);
    assert!(
        matches!(&results[0], Ok(StreamChunk::Done { stop_reason }) if stop_reason == "max_tokens")
    );
}

async fn collect(events: &[&str]) -> Vec<Result<StreamChunk, crate::error::LLMError>> {
    let chunks: Vec<Result<Bytes, reqwest::Error>> = vec![Ok(Bytes::from(events.concat()))];
    create_responses_stream_chunks(create_mock_response(chunks))
        .collect()
        .await
}

const CALL_ADDED: &str = "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"get_weather\",\"arguments\":\"\"}}\n\n";
const HALF_ARGUMENTS: &str = "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":0,\"delta\":\"{\\\"a\\\":\"}\n\n";
const OUT_OF_TOKENS: &str = "data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n\n";

fn completed_calls(results: &[Result<StreamChunk, crate::error::LLMError>]) -> usize {
    results
        .iter()
        .filter(|r| matches!(r, Ok(StreamChunk::ToolUseComplete { .. })))
        .count()
}

/// The output budget ran out midway through a call's arguments: `{"a":` is
/// no call to make.
#[tokio::test]
async fn a_call_cut_off_by_an_incomplete_response_is_not_completed() {
    let results = collect(&[CALL_ADDED, HALF_ARGUMENTS, OUT_OF_TOKENS]).await;

    assert_eq!(completed_calls(&results), 0, "{results:?}");
    assert!(matches!(
        results.last(),
        Some(Ok(StreamChunk::Done { stop_reason })) if stop_reason == "max_tokens"
    ));
}

#[tokio::test]
async fn a_function_item_done_as_incomplete_is_not_completed() {
    let item_done = "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"status\":\"incomplete\",\"call_id\":\"call_1\",\"name\":\"get_weather\",\"arguments\":\"{\\\"a\\\":\"}}\n\n";
    let results = collect(&[CALL_ADDED, HALF_ARGUMENTS, item_done, OUT_OF_TOKENS]).await;

    assert_eq!(completed_calls(&results), 0, "{results:?}");
}

/// The first terminal event is the outcome: a `[DONE]` after it is not a
/// second, different ending.
#[tokio::test]
async fn a_done_sentinel_after_the_outcome_adds_no_second_ending() {
    let filtered = "data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"content_filter\"}}}\n\n";
    let results = collect(&[filtered, "data: [DONE]\n\n"]).await;

    assert_eq!(results.len(), 1, "{results:?}");
    assert!(matches!(
        &results[0],
        Ok(StreamChunk::Done { stop_reason }) if stop_reason == "content_filtered"
    ));
}

const CONTENT_FILTERED: &str = "data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"content_filter\"}}}\n\n";

fn assert_one_filtered_ending(results: &[Result<StreamChunk, crate::error::LLMError>]) {
    assert_eq!(results.len(), 1, "{results:?}");
    assert!(matches!(
        &results[0],
        Ok(StreamChunk::Done { stop_reason }) if stop_reason == "content_filtered"
    ));
}

/// A frame that does not parse, after the outcome, is not a second ending.
#[tokio::test]
async fn a_broken_frame_after_the_outcome_adds_no_error() {
    let results = collect(&[CONTENT_FILTERED, "data: {not json\n\n"]).await;

    assert_one_filtered_ending(&results);
}

/// Nor is a connection reset after it: nothing more is read from upstream.
#[tokio::test]
async fn a_reset_after_the_outcome_adds_no_error() {
    let response = create_mock_response_then_reset(CONTENT_FILTERED.to_string());
    let results: Vec<_> = create_responses_stream_chunks(response).collect().await;

    assert_one_filtered_ending(&results);
}

/// A reset before any outcome is still the error it was.
#[tokio::test]
async fn a_reset_before_the_outcome_is_an_error() {
    let response = create_mock_response_then_reset(CALL_ADDED.to_string());
    let results: Vec<_> = create_responses_stream_chunks(response).collect().await;

    assert_eq!(results.len(), 2, "{results:?}");
    assert!(matches!(
        &results[1],
        Err(crate::error::LLMError::HttpError(_))
    ));
}

/// A response whose body is cut by a connection reset after `data`.
fn create_mock_response_then_reset(data: String) -> reqwest::Response {
    use http_body_util::StreamBody;

    let frames: Vec<Result<hyper::body::Frame<Bytes>, std::io::Error>> = vec![
        Ok(hyper::body::Frame::data(Bytes::from(data))),
        Err(std::io::Error::new(
            std::io::ErrorKind::ConnectionReset,
            "connection reset",
        )),
    ];
    let body = reqwest::Body::wrap(StreamBody::new(futures::stream::iter(frames)));
    http::Response::builder()
        .status(200)
        .body(body)
        .unwrap()
        .into()
}

fn create_mock_response(chunks: Vec<Result<Bytes, reqwest::Error>>) -> reqwest::Response {
    use http_body_util::StreamBody;
    use reqwest::Body;

    let frame_stream = futures::stream::iter(
        chunks
            .into_iter()
            .map(|chunk| chunk.map(hyper::body::Frame::data)),
    );

    let body = StreamBody::new(frame_stream);
    let body = Body::wrap(body);

    let http_response = http::Response::builder().status(200).body(body).unwrap();

    http_response.into()
}

#[tokio::test]
async fn a_terminal_outcome_ends_the_stream_when_upstream_stays_open() {
    use futures::FutureExt;
    let frame = Ok::<_, std::io::Error>(Bytes::from_static(CONTENT_FILTERED.as_bytes()));
    let body = reqwest::Body::wrap_stream(
        futures::stream::iter([frame]).chain(futures::stream::pending()),
    );
    let response: reqwest::Response = http::Response::new(body).into();
    let mut stream = create_responses_stream_chunks(response);
    let outcome = stream
        .next()
        .now_or_never()
        .flatten()
        .expect("expected terminal outcome");
    assert_one_filtered_ending(&[outcome]);
    let next = stream.next().now_or_never();
    assert!(
        matches!(next, Some(None)),
        "expected immediate EOF after terminal frames, got {next:?}"
    );
}
