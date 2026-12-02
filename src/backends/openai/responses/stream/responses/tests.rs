use super::*;
use crate::error::LLMError;
use bytes::Bytes;
use futures::stream::StreamExt;

#[tokio::test]
async fn responses_stream_responses_emits_text_and_usage() {
    let text_event = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n";
    let done_event = "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n";
    let data = format!("{text_event}{done_event}");

    let chunks: Vec<Result<Bytes, reqwest::Error>> = vec![Ok(Bytes::from(data))];
    let response = create_mock_response(chunks);
    let mut stream = create_responses_stream_responses(response, false);

    let mut text = String::new();
    let mut usage_seen = false;
    while let Some(result) = stream.next().await {
        let result = result.unwrap();
        if let Some(choice) = result.choices.first() {
            if let Some(content) = &choice.delta.content {
                text.push_str(content);
            }
        }
        if result.usage.is_some() {
            usage_seen = true;
        }
    }

    assert_eq!(text, "Hello");
    assert!(usage_seen);
}

#[tokio::test]
async fn responses_stream_responses_normalizes_tool_calls() {
    let added = "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"get_weather\",\"arguments\":\"\"}}\n\n";
    let delta = "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":0,\"delta\":\"{\\\"city\\\":\\\"Paris\\\"\"}\n\n";
    let done = "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_1\",\"output_index\":0,\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}\n\n";
    let completed = "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n";
    let data = format!("{added}{delta}{done}{completed}");

    let chunks: Vec<Result<Bytes, reqwest::Error>> = vec![Ok(Bytes::from(data))];
    let response = create_mock_response(chunks);
    let mut stream = create_responses_stream_responses(response, true);

    let mut tool_calls = Vec::new();
    while let Some(result) = stream.next().await {
        let result = result.unwrap();
        if let Some(choice) = result.choices.first() {
            if let Some(calls) = &choice.delta.tool_calls {
                tool_calls.extend(calls.clone());
            }
        }
    }

    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].id, "call_1");
    assert_eq!(tool_calls[0].function.name, "get_weather");
    assert_eq!(tool_calls[0].function.arguments, "{\"city\":\"Paris\"}");
}

async fn collect(events: &[&str]) -> Vec<Result<crate::chat::StreamResponse, LLMError>> {
    let chunks: Vec<Result<Bytes, reqwest::Error>> = vec![Ok(Bytes::from(events.concat()))];
    create_responses_stream_responses(create_mock_response(chunks), false)
        .collect()
        .await
}

const TEXT_DELTA: &str = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hel\"}\n\n";

/// A failed response used to be dropped: its partial text then read as a
/// whole answer.
#[tokio::test]
async fn a_failed_response_is_an_error_after_its_partial_text() {
    let failed = "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"server_error\",\"message\":\"The model failed\"}}}\n\n";
    let results = collect(&[TEXT_DELTA, failed]).await;

    assert_eq!(results.len(), 2);
    assert!(results[0].is_ok());
    let error = results[1].as_ref().unwrap_err().to_string();
    assert!(error.contains("server_error: The model failed"), "{error}");
}

#[tokio::test]
async fn a_stream_error_event_is_an_error() {
    let error_event =
        "data: {\"type\":\"error\",\"code\":\"rate_limit_exceeded\",\"message\":\"Slow down\"}\n\n";
    let results = collect(&[TEXT_DELTA, error_event]).await;

    assert_eq!(results.len(), 2);
    let error = results[1].as_ref().unwrap_err().to_string();
    assert!(error.contains("rate_limit_exceeded: Slow down"), "{error}");
}

/// A spent output budget is not a failure: the text stands and the last
/// choice says `length`.
#[tokio::test]
async fn an_incomplete_response_finishes_with_its_reason_and_usage() {
    let incomplete = "data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n";
    let results = collect(&[TEXT_DELTA, incomplete]).await;

    assert_eq!(results.len(), 3);
    let finish = results[1].as_ref().unwrap();
    assert_eq!(finish.choices[0].finish_reason.as_deref(), Some("length"));
    assert!(results[2].as_ref().unwrap().usage.is_some());
}

/// A stream that stops with no terminal event was cut off.
#[tokio::test]
async fn a_stream_that_just_stops_is_an_error() {
    let results = collect(&[TEXT_DELTA]).await;

    assert_eq!(results.len(), 2);
    let error = results[1].as_ref().unwrap_err().to_string();
    assert!(
        error.contains("ended before the response completed"),
        "{error}"
    );
}

#[tokio::test]
async fn a_completed_stream_ends_without_an_error() {
    let completed = "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n";
    let results = collect(&[TEXT_DELTA, completed]).await;

    assert_eq!(results.len(), 2);
    assert!(results.iter().all(Result::is_ok));
}

/// With calls handed on whole (`normalize_response`), one cut off midway by
/// a spent output budget is not handed on at all.
#[tokio::test]
async fn a_normalized_call_cut_off_by_an_incomplete_response_is_dropped() {
    let added = "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"get_weather\",\"arguments\":\"\"}}\n\n";
    let half = "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":0,\"delta\":\"{\\\"a\\\":\"}\n\n";
    let item_done = "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"status\":\"incomplete\",\"call_id\":\"call_1\",\"name\":\"get_weather\",\"arguments\":\"{\\\"a\\\":\"}}\n\n";
    let incomplete = "data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n\n";
    for events in [
        vec![added, half, incomplete],
        vec![added, half, item_done, incomplete],
    ] {
        let chunks: Vec<Result<Bytes, reqwest::Error>> = vec![Ok(Bytes::from(events.concat()))];
        let results: Vec<_> = create_responses_stream_responses(create_mock_response(chunks), true)
            .collect()
            .await;

        let calls = results
            .iter()
            .filter_map(|r| r.as_ref().ok()?.choices.first()?.delta.tool_calls.as_ref())
            .count();
        assert_eq!(calls, 0, "{results:?}");
        let finish = results.last().unwrap().as_ref().unwrap();
        assert_eq!(finish.choices[0].finish_reason.as_deref(), Some("length"));
    }
}

#[tokio::test]
async fn a_done_sentinel_after_a_failure_adds_nothing() {
    let failed = "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"server_error\",\"message\":\"The model failed\"}}}\n\n";
    let results = collect(&[TEXT_DELTA, failed, "data: [DONE]\n\n"]).await;

    assert_eq!(results.len(), 2, "{results:?}");
    assert!(results[1].is_err());
}

const INCOMPLETE_WITH_USAGE: &str = "data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"content_filter\"},\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n";

/// The outcome and its usage are handed on, and that is all.
fn assert_one_filtered_ending(results: &[Result<crate::chat::StreamResponse, LLMError>]) {
    assert_eq!(results.len(), 2, "{results:?}");
    let finish = results[0].as_ref().unwrap();
    assert_eq!(
        finish.choices[0].finish_reason.as_deref(),
        Some("content_filter")
    );
    assert!(results[1].as_ref().unwrap().usage.is_some());
}

/// A frame that does not parse, after the outcome, is not a second ending.
#[tokio::test]
async fn a_broken_frame_after_the_outcome_adds_no_error() {
    let results = collect(&[INCOMPLETE_WITH_USAGE, "data: {not json\n\n"]).await;

    assert_one_filtered_ending(&results);
}

/// Nor is a connection reset after it: nothing more is read from upstream.
#[tokio::test]
async fn a_reset_after_the_outcome_adds_no_error() {
    let response = create_mock_response_then_reset(INCOMPLETE_WITH_USAGE.to_string());
    let results: Vec<_> = create_responses_stream_responses(response, false)
        .collect()
        .await;

    assert_one_filtered_ending(&results);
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
    let frame = Ok::<_, std::io::Error>(Bytes::from_static(INCOMPLETE_WITH_USAGE.as_bytes()));
    let body = reqwest::Body::wrap_stream(
        futures::stream::iter([frame]).chain(futures::stream::pending()),
    );
    let response: reqwest::Response = http::Response::new(body).into();
    let mut stream = create_responses_stream_responses(response, false);
    let outcome = stream
        .next()
        .now_or_never()
        .flatten()
        .expect("expected terminal outcome");
    let usage = stream
        .next()
        .now_or_never()
        .flatten()
        .expect("expected terminal usage");
    assert_one_filtered_ending(&[outcome, usage]);
    let next = stream.next().now_or_never();
    assert!(
        matches!(next, Some(None)),
        "expected immediate EOF after terminal frames, got {next:?}"
    );
}
