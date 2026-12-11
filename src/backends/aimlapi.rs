//! AI/ML API client implementation for chat functionality.
//!
//! AI/ML API exposes an OpenAI-compatible endpoint at <https://api.aimlapi.com/v1>
//! that gives access to models from many vendors with a single API key.
//! API keys are available at <https://aimlapi.com/app/keys>.

use crate::{
    builder::LLMBackend,
    chat::{StructuredOutputFormat, Tool, ToolChoice},
    completion::{CompletionProvider, CompletionRequest, CompletionResponse},
    embedding::EmbeddingProvider,
    error::LLMError,
    models::{ModelListRequest, ModelListResponse, ModelsProvider, StandardModelListResponse},
    providers::openai_compatible::{OpenAICompatibleProvider, OpenAIProviderConfig},
    stt::SpeechToTextProvider,
    tts::TextToSpeechProvider,
    LLMProvider,
};
use async_trait::async_trait;

/// AI/ML API configuration for the generic provider
pub struct AimlApiConfig;

impl OpenAIProviderConfig for AimlApiConfig {
    const PROVIDER_NAME: &'static str = "AI/ML API";
    const DEFAULT_BASE_URL: &'static str = "https://api.aimlapi.com/v1/";
    const DEFAULT_MODEL: &'static str = "openai/gpt-4.1-mini";
    const SUPPORTS_REASONING_EFFORT: bool = false;
    const SUPPORTS_STRUCTURED_OUTPUT: bool = true;
    const SUPPORTS_PARALLEL_TOOL_CALLS: bool = false;
}

pub type AimlApi = OpenAICompatibleProvider<AimlApiConfig>;

impl AimlApi {
    /// Creates a new AI/ML API client with the specified configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn with_config(
        api_key: impl Into<String>,
        base_url: Option<String>,
        model: Option<String>,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
        timeout_seconds: Option<u64>,
        system: Option<String>,
        top_p: Option<f32>,
        top_k: Option<u32>,
        tools: Option<Vec<Tool>>,
        tool_choice: Option<ToolChoice>,
        extra_body: Option<serde_json::Value>,
        _embedding_encoding_format: Option<String>,
        _embedding_dimensions: Option<u32>,
        reasoning_effort: Option<String>,
        json_schema: Option<StructuredOutputFormat>,
        parallel_tool_calls: Option<bool>,
        normalize_response: Option<bool>,
    ) -> Self {
        OpenAICompatibleProvider::<AimlApiConfig>::new(
            api_key,
            base_url,
            model,
            max_tokens,
            temperature,
            timeout_seconds,
            system,
            top_p,
            top_k,
            tools,
            tool_choice,
            reasoning_effort,
            json_schema,
            None, // voice - not exposed through this backend
            extra_body,
            parallel_tool_calls,
            normalize_response,
            None, // embedding_encoding_format - not exposed through this backend
            None, // embedding_dimensions - not exposed through this backend
        )
    }
}

impl LLMProvider for AimlApi {
    fn tools(&self) -> Option<&[Tool]> {
        self.config.tools.as_deref()
    }
}

#[async_trait]
impl CompletionProvider for AimlApi {
    async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse, LLMError> {
        Ok(CompletionResponse {
            text: "AI/ML API completion not implemented.".into(),
        })
    }
}

#[async_trait]
impl EmbeddingProvider for AimlApi {
    async fn embed(&self, _text: Vec<String>) -> Result<Vec<Vec<f32>>, LLMError> {
        Err(LLMError::ProviderError(
            "Embedding not supported".to_string(),
        ))
    }
}

#[async_trait]
impl SpeechToTextProvider for AimlApi {
    async fn transcribe(&self, _audio: Vec<u8>) -> Result<String, LLMError> {
        Err(LLMError::ProviderError(
            "AI/ML API does not implement speech to text endpoint yet.".into(),
        ))
    }
}

#[async_trait]
impl TextToSpeechProvider for AimlApi {}

#[async_trait]
impl ModelsProvider for AimlApi {
    async fn list_models(
        &self,
        _request: Option<&ModelListRequest>,
    ) -> Result<Box<dyn ModelListResponse>, LLMError> {
        if self.config.api_key.is_empty() {
            return Err(LLMError::AuthError("Missing AI/ML API key".to_string()));
        }

        let url = self
            .config
            .base_url
            .join("models")
            .map_err(|e| LLMError::HttpError(e.to_string()))?;

        let resp = self
            .client
            .get(url)
            .bearer_auth(&self.config.api_key)
            .send()
            .await?
            .error_for_status()?;

        let result = StandardModelListResponse {
            inner: resp.json().await?,
            backend: LLMBackend::AimlApi,
        };
        Ok(Box::new(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{ChatMessage, ChatProvider};

    const TEST_KEY: &str = "test-aimlapi-key";

    const CHAT_RESPONSE: &str = r#"{
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "openai/gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "pong"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    }"#;

    fn client(base_url: Option<String>) -> AimlApi {
        AimlApi::with_config(
            TEST_KEY, base_url, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None,
        )
    }

    fn ping() -> Vec<ChatMessage> {
        vec![ChatMessage::user().content("ping").build()]
    }

    #[test]
    fn default_endpoint_is_exact_aimlapi_host() {
        let provider = client(None);
        let url = provider.base_url();
        assert_eq!(url.scheme(), "https");
        assert_eq!(url.host_str(), Some("api.aimlapi.com"));
        assert_eq!(url.path(), "/v1/");
        assert_eq!(provider.config.model, "openai/gpt-4.1-mini");
    }

    #[test]
    fn backend_parses_from_name() {
        assert_eq!(
            "aimlapi".parse::<LLMBackend>().unwrap(),
            LLMBackend::AimlApi
        );
    }

    #[tokio::test]
    async fn chat_sends_bearer_key_to_chat_completions() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", "/v1/chat/completions")
            .match_header("authorization", format!("Bearer {TEST_KEY}").as_str())
            .match_body(mockito::Matcher::PartialJsonString(
                r#"{"model":"openai/gpt-4.1-mini"}"#.into(),
            ))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(CHAT_RESPONSE)
            .create_async()
            .await;

        let provider = client(Some(format!("{}/v1/", server.url())));
        let response = provider.chat(&ping()).await.expect("chat succeeds");

        assert_eq!(response.text().as_deref(), Some("pong"));
        mock.assert_async().await;
    }

    #[tokio::test]
    async fn list_models_uses_configured_base_url() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("GET", "/v1/models")
            .match_header("authorization", format!("Bearer {TEST_KEY}").as_str())
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                r#"{"object":"list","data":[{"id":"openai/gpt-4.1-mini","object":"model"}]}"#,
            )
            .create_async()
            .await;

        let provider = client(Some(format!("{}/v1/", server.url())));
        let models = provider.list_models(None).await.expect("models listed");

        assert_eq!(models.get_models(), vec!["openai/gpt-4.1-mini".to_string()]);
        mock.assert_async().await;
    }

    #[tokio::test]
    async fn key_is_not_forwarded_on_redirect_to_another_host() {
        let mut foreign = mockito::Server::new_async().await;
        let leaked = foreign
            .mock("POST", "/v1/chat/completions")
            .match_header("authorization", mockito::Matcher::Regex(".+".into()))
            .expect(0)
            .create_async()
            .await;
        let clean = foreign
            .mock("POST", "/v1/chat/completions")
            .match_header("authorization", mockito::Matcher::Missing)
            .with_status(401)
            .with_body(r#"{"error":{"message":"unauthorized"}}"#)
            .create_async()
            .await;

        let mut origin = mockito::Server::new_async().await;
        // `localhost` vs `127.0.0.1` gives the redirect target a different host.
        let target = foreign.url().replace("127.0.0.1", "localhost") + "/v1/chat/completions";
        let redirect = origin
            .mock("POST", "/v1/chat/completions")
            .match_header("authorization", format!("Bearer {TEST_KEY}").as_str())
            .with_status(307)
            .with_header("location", &target)
            .create_async()
            .await;

        let provider = client(Some(format!("{}/v1/", origin.url())));
        let result = provider.chat(&ping()).await;

        assert!(result.is_err(), "foreign host rejects the request");
        redirect.assert_async().await;
        clean.assert_async().await;
        leaked.assert_async().await;
    }
}
