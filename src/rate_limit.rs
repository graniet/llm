//! Rate-limit and retry hints from a provider's non-success answer.
//!
//! Header names follow the providers' rate-limit docs (checked 2026-12-02):
//! - OpenAI and Azure OpenAI: `x-ratelimit-{limit,remaining,reset}-{requests,tokens}`.
//!   OpenAI sends `retry-after` (seconds); Azure sends `retry-after-ms`.
//!   The reset values differ in format (OpenAI "6m0s", Azure a bare number),
//!   so they are kept as the provider sent them.
//! - Anthropic: `anthropic-ratelimit-{requests,tokens,input-tokens,output-tokens}-{limit,remaining,reset}`
//!   (reset is an RFC 3339 timestamp) and `retry-after` (seconds).

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::header::HeaderMap;

use crate::error::LLMError;

const RETRY_AFTER_MS: &str = "retry-after-ms";
const RETRY_AFTER: &str = "retry-after";
const OPENAI_PREFIX: &str = "x-ratelimit";
const ANTHROPIC_PREFIX: &str = "anthropic-ratelimit";
/// Anthropic reports tokens in up to three families; the one closest to its
/// limit is the one that explains a 429.
const ANTHROPIC_TOKEN_FAMILIES: [&str; 3] = ["tokens", "input-tokens", "output-tokens"];

/// What the provider said about its limits when it refused a request.
/// Every field is optional: providers send different subsets, and most
/// non-429 answers carry none of them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RateLimitInfo {
    /// How long the provider asked the caller to wait.
    pub retry_after: Option<Duration>,
    pub limit_requests: Option<u64>,
    pub remaining_requests: Option<u64>,
    pub limit_tokens: Option<u64>,
    pub remaining_tokens: Option<u64>,
    /// When the request budget resets, in the provider's own format.
    pub reset_requests: Option<String>,
    /// When the token budget resets, in the provider's own format.
    pub reset_tokens: Option<String>,
    /// The provider's error code from the body (`error.code`, else `error.type`).
    pub provider_code: Option<String>,
}

impl RateLimitInfo {
    /// Reads the hints from an error answer's headers and body.
    pub fn from_response(headers: &HeaderMap, body: &str) -> Self {
        Self::from_response_at(headers, body, SystemTime::now())
    }

    fn from_response_at(headers: &HeaderMap, body: &str, now: SystemTime) -> Self {
        let openai = |kind: &str, scope: &str| {
            header_str(headers, &format!("{OPENAI_PREFIX}-{kind}-{scope}"))
        };
        let anthropic_requests =
            |kind: &str| header_str(headers, &format!("{ANTHROPIC_PREFIX}-requests-{kind}"));
        let anthropic_tokens = tightest_anthropic_token_family(headers);
        let anthropic_tokens_field = |kind: &str| {
            anthropic_tokens.and_then(|family| {
                header_str(headers, &format!("{ANTHROPIC_PREFIX}-{family}-{kind}"))
            })
        };

        Self {
            retry_after: retry_after(headers, now),
            limit_requests: parse_u64(
                openai("limit", "requests").or_else(|| anthropic_requests("limit")),
            ),
            remaining_requests: parse_u64(
                openai("remaining", "requests").or_else(|| anthropic_requests("remaining")),
            ),
            limit_tokens: parse_u64(
                openai("limit", "tokens").or_else(|| anthropic_tokens_field("limit")),
            ),
            remaining_tokens: parse_u64(
                openai("remaining", "tokens").or_else(|| anthropic_tokens_field("remaining")),
            ),
            reset_requests: openai("reset", "requests")
                .or_else(|| anthropic_requests("reset"))
                .map(str::to_owned),
            reset_tokens: openai("reset", "tokens")
                .or_else(|| anthropic_tokens_field("reset"))
                .map(str::to_owned),
            provider_code: provider_code(body),
        }
    }
}

/// Builds [`LLMError::UpstreamStatus`] from a non-success response. Headers
/// are read before the body is consumed. `source` names the API in the
/// message ("Azure OpenAI API" → "Azure OpenAI API returned error status: 429 …").
pub(crate) async fn upstream_status_error(source: &str, response: reqwest::Response) -> LLMError {
    let status = response.status();
    // Headers first: reading the body consumes the response.
    let mut rate_limit = RateLimitInfo::from_response(response.headers(), "");
    let body = response
        .text()
        .await
        .unwrap_or_else(|err| format!("<failed to read error body: {err}>"));
    rate_limit.provider_code = provider_code(&body);
    LLMError::UpstreamStatus {
        status: status.as_u16(),
        message: format!("{source} returned error status: {status}"),
        body,
        rate_limit: Box::new(rate_limit),
    }
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn parse_u64(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.parse().ok())
}

/// `retry-after-ms` wins over `retry-after`; `retry-after` is either seconds
/// or an HTTP date (a date in the past means "now").
fn retry_after(headers: &HeaderMap, now: SystemTime) -> Option<Duration> {
    if let Some(ms) = parse_u64(header_str(headers, RETRY_AFTER_MS)) {
        return Some(Duration::from_millis(ms));
    }
    let value = header_str(headers, RETRY_AFTER)?;
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(Duration::from_secs(seconds));
    }
    let at = chrono::DateTime::parse_from_rfc2822(value).ok()?;
    let at = UNIX_EPOCH.checked_add(Duration::from_secs(u64::try_from(at.timestamp()).ok()?))?;
    Some(at.duration_since(now).unwrap_or(Duration::ZERO))
}

fn tightest_anthropic_token_family(headers: &HeaderMap) -> Option<&'static str> {
    ANTHROPIC_TOKEN_FAMILIES
        .into_iter()
        .filter_map(|family| {
            let remaining = parse_u64(header_str(
                headers,
                &format!("{ANTHROPIC_PREFIX}-{family}-remaining"),
            ))?;
            Some((family, remaining))
        })
        .min_by_key(|(_, remaining)| *remaining)
        .map(|(family, _)| family)
}

fn provider_code(body: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let error = value.get("error")?;
    let code = [error.get("code"), error.get("type")]
        .into_iter()
        .flatten()
        .find_map(|code| match code {
            serde_json::Value::String(s) if !s.is_empty() => Some(s.clone()),
            serde_json::Value::Number(n) => Some(n.to_string()),
            _ => None,
        });
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::header::{HeaderName, HeaderValue};

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        pairs
            .iter()
            .map(|(name, value)| {
                (
                    HeaderName::from_bytes(name.as_bytes()).unwrap(),
                    HeaderValue::from_str(value).unwrap(),
                )
            })
            .collect()
    }

    fn at(unix_seconds: u64) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(unix_seconds)
    }

    #[test]
    fn retry_after_ms_wins_over_seconds() {
        let info = RateLimitInfo::from_response(
            &headers(&[("retry-after-ms", "1500"), ("retry-after", "2")]),
            "",
        );
        assert_eq!(info.retry_after, Some(Duration::from_millis(1500)));
    }

    #[test]
    fn retry_after_seconds() {
        let info = RateLimitInfo::from_response(&headers(&[("retry-after", "7")]), "");
        assert_eq!(info.retry_after, Some(Duration::from_secs(7)));
    }

    #[test]
    fn retry_after_http_date_is_relative_to_now() {
        // Wed, 21 Oct 2015 07:28:00 GMT = 1445412480
        let h = headers(&[("retry-after", "Wed, 21 Oct 2015 07:28:00 GMT")]);
        let info = RateLimitInfo::from_response_at(&h, "", at(1_445_412_480 - 30));
        assert_eq!(info.retry_after, Some(Duration::from_secs(30)));
        let past = RateLimitInfo::from_response_at(&h, "", at(1_445_412_480 + 30));
        assert_eq!(past.retry_after, Some(Duration::ZERO));
    }

    #[test]
    fn unparseable_or_missing_headers_give_none() {
        let info = RateLimitInfo::from_response(
            &headers(&[
                ("retry-after", "soon"),
                ("x-ratelimit-remaining-tokens", "n/a"),
            ]),
            "not json",
        );
        assert_eq!(info, RateLimitInfo::default());
    }

    #[test]
    fn openai_and_azure_headers() {
        let h = headers(&[
            ("x-ratelimit-limit-requests", "60"),
            ("x-ratelimit-remaining-requests", "59"),
            ("x-ratelimit-limit-tokens", "150000"),
            ("x-ratelimit-remaining-tokens", "0"),
            ("x-ratelimit-reset-requests", "1s"),
            ("x-ratelimit-reset-tokens", "6m0s"),
        ]);
        let body = r#"{"error":{"code":"429","message":"Requests exceeded token rate limit"}}"#;
        let info = RateLimitInfo::from_response(&h, body);
        assert_eq!(
            info,
            RateLimitInfo {
                retry_after: None,
                limit_requests: Some(60),
                remaining_requests: Some(59),
                limit_tokens: Some(150_000),
                remaining_tokens: Some(0),
                reset_requests: Some("1s".into()),
                reset_tokens: Some("6m0s".into()),
                provider_code: Some("429".into()),
            }
        );
    }

    #[test]
    fn anthropic_headers_pick_the_tightest_token_family() {
        let h = headers(&[
            ("retry-after", "12"),
            ("anthropic-ratelimit-requests-limit", "50"),
            ("anthropic-ratelimit-requests-remaining", "49"),
            ("anthropic-ratelimit-requests-reset", "2026-12-02T10:00:00Z"),
            ("anthropic-ratelimit-input-tokens-limit", "40000"),
            ("anthropic-ratelimit-input-tokens-remaining", "0"),
            (
                "anthropic-ratelimit-input-tokens-reset",
                "2026-12-02T10:00:12Z",
            ),
            ("anthropic-ratelimit-output-tokens-limit", "8000"),
            ("anthropic-ratelimit-output-tokens-remaining", "8000"),
        ]);
        let body = r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#;
        let info = RateLimitInfo::from_response(&h, body);
        assert_eq!(info.retry_after, Some(Duration::from_secs(12)));
        assert_eq!(info.limit_requests, Some(50));
        assert_eq!(info.remaining_requests, Some(49));
        assert_eq!(info.reset_requests.as_deref(), Some("2026-12-02T10:00:00Z"));
        assert_eq!(info.limit_tokens, Some(40_000));
        assert_eq!(info.remaining_tokens, Some(0));
        assert_eq!(info.reset_tokens.as_deref(), Some("2026-12-02T10:00:12Z"));
        assert_eq!(info.provider_code.as_deref(), Some("rate_limit_error"));
    }

    #[test]
    fn numeric_error_code_is_kept() {
        let info = RateLimitInfo::from_response(&HeaderMap::new(), r#"{"error":{"code":429}}"#);
        assert_eq!(info.provider_code.as_deref(), Some("429"));
    }
}
