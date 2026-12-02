//! Azure OpenAI API client implementation for chat and completion functionality.
//!
//! This module provides integration with Azure OpenAI's GPT models through their API.

use std::{collections::HashMap, sync::Arc};

#[cfg(feature = "azure_openai")]
use crate::rate_limit::upstream_status_error;
use crate::{
    builder::LLMBackend,
    chat::Tool,
    chat::{
        ChatMessage, ChatProvider, ChatRole, MessageType, StreamChunk, StreamResponse,
        StructuredOutputFormat,
    },
    completion::{CompletionProvider, CompletionRequest, CompletionResponse},
    embedding::EmbeddingProvider,
    error::LLMError,
    models::{ModelListRequest, ModelListResponse, ModelsProvider, StandardModelListResponse},
    stt::SpeechToTextProvider,
    tts::TextToSpeechProvider,
    LLMProvider,
};
use crate::{
    chat::{ChatResponse, ToolChoice},
    FunctionCall, ToolCall,
};
use async_trait::async_trait;
use either::*;
#[cfg(feature = "azure_openai")]
use futures::{Stream, StreamExt};
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};

/// Configuration for the Azure OpenAI client.
#[derive(Debug)]
pub struct AzureOpenAIConfig {
    /// API key for authentication.
    pub api_key: String,
    /// API version string.
    pub api_version: Option<String>,
    /// Base URL for API requests.
    pub base_url: Url,
    /// Resource endpoint (`https://<resource>.services.ai.azure.com/`) for the
    /// model inference (`models/...`) and provider (`providers/...`) routes.
    pub endpoint: Url,
    /// Model identifier.
    pub model: String,
    /// Maximum tokens to generate in responses.
    pub max_tokens: Option<u32>,
    /// Sampling temperature for response randomness.
    pub temperature: Option<f32>,
    /// System prompt to guide model behavior.
    pub system: Option<String>,
    /// Request timeout in seconds.
    pub timeout_seconds: Option<u64>,
    /// Top-p (nucleus) sampling parameter.
    pub top_p: Option<f32>,
    /// Top-k sampling parameter.
    pub top_k: Option<u32>,
    /// Available tools for the model to use.
    pub tools: Option<Vec<Tool>>,
    /// Tool choice configuration.
    pub tool_choice: Option<ToolChoice>,
    /// Encoding format for embeddings.
    pub embedding_encoding_format: Option<String>,
    /// Dimensions for embeddings.
    pub embedding_dimensions: Option<u32>,
    /// Reasoning effort level.
    pub reasoning_effort: Option<String>,
    /// JSON schema for structured output.
    pub json_schema: Option<StructuredOutputFormat>,
}

/// Client for interacting with Azure OpenAI's API.
///
/// Provides methods for chat and completion requests using Azure OpenAI's models.
///
/// The client uses `Arc` internally for configuration, making cloning cheap.
#[derive(Debug, Clone)]
pub struct AzureOpenAI {
    /// Shared configuration wrapped in Arc for cheap cloning.
    pub config: Arc<AzureOpenAIConfig>,
    /// HTTP client for making requests.
    pub client: Client,
}

/// Individual message in an OpenAI chat conversation.
#[derive(Serialize, Debug)]
struct AzureOpenAIChatMessage<'a> {
    #[allow(dead_code)]
    role: &'a str,
    #[serde(
        skip_serializing_if = "Option::is_none",
        with = "either::serde_untagged_optional"
    )]
    content: Option<Either<Vec<AzureMessageContent<'a>>, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<AzureOpenAIToolCall<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
}

impl<'a> From<&'a ChatMessage> for AzureOpenAIChatMessage<'a> {
    fn from(chat_msg: &'a ChatMessage) -> Self {
        Self {
            role: match chat_msg.role {
                ChatRole::User => "user",
                ChatRole::Assistant => "assistant",
            },
            tool_call_id: None,
            content: match &chat_msg.message_type {
                MessageType::Text => Some(Right(chat_msg.content.clone())),
                // Image case is handled separately above
                MessageType::Image(_) => unreachable!(),
                MessageType::Pdf(_) => unimplemented!(),
                MessageType::Audio(_) => None,
                MessageType::ImageURL(url) => {
                    // Clone the URL to create an owned version

                    Some(Left(vec![AzureMessageContent {
                        message_type: Some("image_url"),
                        text: None,
                        image_url: Some(ImageUrlContent { url }),
                        tool_output: None,
                        tool_call_id: None,
                    }]))
                }
                MessageType::ToolUse(_) => None,
                MessageType::ToolResult(_) => None,
            },
            tool_calls: match &chat_msg.message_type {
                MessageType::ToolUse(calls) => {
                    let owned_calls: Vec<AzureOpenAIToolCall> =
                        calls.iter().map(|c| c.into()).collect();
                    Some(owned_calls)
                }
                _ => None,
            },
        }
    }
}

#[derive(Serialize, Debug)]
struct AzureOpenAIFunctionCall<'a> {
    name: &'a str,
    arguments: &'a str,
}

impl<'a> From<&'a FunctionCall> for AzureOpenAIFunctionCall<'a> {
    fn from(value: &'a FunctionCall) -> Self {
        Self {
            name: &value.name,
            arguments: &value.arguments,
        }
    }
}

#[derive(Serialize, Debug)]
struct AzureOpenAIToolCall<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    content_type: &'a str,
    function: AzureOpenAIFunctionCall<'a>,
}

impl<'a> From<&'a ToolCall> for AzureOpenAIToolCall<'a> {
    fn from(value: &'a ToolCall) -> Self {
        Self {
            id: &value.id,
            content_type: "function",
            function: AzureOpenAIFunctionCall::from(&value.function),
        }
    }
}

#[derive(Serialize, Debug)]
struct AzureMessageContent<'a> {
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    message_type: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    image_url: Option<ImageUrlContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "tool_call_id")]
    tool_call_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "content")]
    tool_output: Option<&'a str>,
}

/// Individual image message in an OpenAI chat conversation.
#[derive(Serialize, Debug)]
struct ImageUrlContent<'a> {
    url: &'a str,
}

#[derive(Serialize)]
struct OpenAIEmbeddingRequest {
    model: String,
    input: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    encoding_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
}

/// Request payload for Azure OpenAI's chat API endpoint.
#[derive(Serialize, Debug)]
struct AzureOpenAIChatRequest<'a> {
    model: &'a str,
    messages: Vec<AzureOpenAIChatMessage<'a>>,
    #[serde(
        rename = "max_completion_tokens",
        skip_serializing_if = "Option::is_none"
    )]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<OpenAIResponseFormat>,
}

/// Response from OpenAI's chat API endpoint.
#[derive(Deserialize, Debug)]
struct AzureOpenAIChatResponse {
    choices: Vec<AzureOpenAIChatChoice>,
}

/// Individual choice within an OpenAI chat API response.
#[derive(Deserialize, Debug)]
struct AzureOpenAIChatChoice {
    message: AzureOpenAIChatMsg,
}

/// Message content within an OpenAI chat API response.
#[derive(Deserialize, Debug)]
struct AzureOpenAIChatMsg {
    #[allow(dead_code)]
    role: String,
    content: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Deserialize, Debug)]
struct AzureOpenAIEmbeddingData {
    embedding: Vec<f32>,
}
#[derive(Deserialize, Debug)]
struct OpenAIEmbeddingResponse {
    data: Vec<AzureOpenAIEmbeddingData>,
}

/// Most texts one Cohere embed call accepts.
const COHERE_EMBED_MAX_INPUTS: usize = 96;
/// Most documents one Cohere rerank call accepts.
const COHERE_RERANK_MAX_DOCUMENTS: usize = 1000;
/// API version of the model inference route (`models/embeddings`).
const MODELS_API_VERSION: &str = "2024-05-01-preview";

/// Request for embedding several texts in one call (Cohere embed models).
#[derive(Debug, Clone)]
pub struct EmbeddingBatchRequest {
    /// Texts to embed, 1..=96
    pub inputs: Vec<String>,
    /// Cohere input type (`search_query`, `search_document`, or Azure's `query`,
    /// `document`, `text`); omitted when `None`
    pub input_type: Option<String>,
}

/// Response from batched embedding generation
#[derive(Debug, Clone)]
pub struct EmbeddingBatchResponse {
    /// One embedding per input, in input order
    pub embeddings: Vec<Vec<f32>>,
    /// Prompt tokens, when the service reports usage
    pub prompt_tokens: Option<u32>,
}

/// Request to rerank documents against a query
#[derive(Debug, Clone)]
pub struct RerankRequest {
    /// Query the documents are ranked against
    pub query: String,
    /// Documents to rank, 1..=1000
    pub documents: Vec<String>,
    /// Number of results to return; the service returns all documents when `None`
    pub top_n: Option<usize>,
}

/// One ranked document
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct RerankResult {
    /// Index into the request's `documents`
    pub index: usize,
    /// Relevance score, higher is better
    pub relevance_score: f64,
}

/// Response from reranking
#[derive(Debug, Clone)]
pub struct RerankResponse {
    /// Ranked documents, best first
    pub results: Vec<RerankResult>,
}

#[derive(Serialize)]
struct ModelsEmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    input_type: Option<&'a str>,
}

#[derive(Deserialize)]
struct ModelsEmbeddingData {
    embedding: Vec<f32>,
    index: usize,
}

#[derive(Deserialize)]
struct ModelsEmbeddingUsage {
    prompt_tokens: u32,
}

#[derive(Deserialize)]
struct ModelsEmbeddingResponse {
    data: Vec<ModelsEmbeddingData>,
    usage: Option<ModelsEmbeddingUsage>,
}

#[derive(Serialize)]
struct CohereRerankBody<'a> {
    model: &'a str,
    query: &'a str,
    documents: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    top_n: Option<usize>,
}

#[derive(Deserialize)]
struct CohereRerankResponse {
    results: Vec<RerankResult>,
}

/// Azure's name for a Cohere input type; Azure names pass through unchanged.
fn azure_input_type(input_type: &str) -> &str {
    match input_type {
        "search_query" => "query",
        "search_document" => "document",
        other => other,
    }
}

#[derive(Debug, Default)]
struct AzureToolUseState {
    id: String,
    name: String,
    arguments_buffer: String,
    started: bool,
}

#[derive(Debug, Deserialize)]
struct AzureToolStreamChunk {
    choices: Vec<AzureToolStreamChoice>,
}

#[derive(Debug, Deserialize)]
struct AzureToolStreamChoice {
    delta: AzureToolStreamDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AzureToolStreamDelta {
    content: Option<String>,
    tool_calls: Option<Vec<AzureToolStreamToolCall>>,
}

#[derive(Debug, Deserialize)]
struct AzureToolStreamToolCall {
    index: Option<usize>,
    id: Option<String>,
    function: AzureToolStreamFunction,
}

#[derive(Debug, Deserialize)]
struct AzureToolStreamFunction {
    name: Option<String>,
    #[serde(default)]
    arguments: String,
}

/// An object specifying the format that the model must output.
///Setting to `{ "type": "json_schema", "json_schema": {...} }` enables Structured Outputs which ensures the model will match your supplied JSON schema. Learn more in the [Structured Outputs guide](https://platform.openai.com/docs/guides/structured-outputs).
/// Setting to `{ "type": "json_object" }` enables the older JSON mode, which ensures the message the model generates is valid JSON. Using `json_schema` is preferred for models that support it.
#[derive(Deserialize, Debug, Serialize)]
enum OpenAIResponseType {
    #[serde(rename = "text")]
    Text,
    #[serde(rename = "json_schema")]
    JsonSchema,
    #[serde(rename = "json_object")]
    JsonObject,
}

#[derive(Deserialize, Debug, Serialize)]
struct OpenAIResponseFormat {
    #[serde(rename = "type")]
    response_type: OpenAIResponseType,
    #[serde(skip_serializing_if = "Option::is_none")]
    json_schema: Option<StructuredOutputFormat>,
}

impl From<StructuredOutputFormat> for OpenAIResponseFormat {
    /// Modify the schema to ensure that it meets OpenAI's requirements.
    fn from(structured_response_format: StructuredOutputFormat) -> Self {
        // It's possible to pass a StructuredOutputJsonSchema without an actual schema.
        // In this case, just pass the StructuredOutputJsonSchema object without modifying it.
        match structured_response_format.schema {
            None => OpenAIResponseFormat {
                response_type: OpenAIResponseType::JsonSchema,
                json_schema: Some(structured_response_format),
            },
            Some(mut schema) => {
                // Although [OpenAI's specifications](https://platform.openai.com/docs/guides/structured-outputs?api-mode=chat#additionalproperties-false-must-always-be-set-in-objects) say that the "additionalProperties" field is required, my testing shows that it is not.
                // Just to be safe, add it to the schema if it is missing.
                schema = if schema.get("additionalProperties").is_none() {
                    schema["additionalProperties"] = serde_json::json!(false);
                    schema
                } else {
                    schema
                };

                OpenAIResponseFormat {
                    response_type: OpenAIResponseType::JsonSchema,
                    json_schema: Some(StructuredOutputFormat {
                        name: structured_response_format.name,
                        description: structured_response_format.description,
                        schema: Some(schema),
                        strict: structured_response_format.strict,
                    }),
                }
            }
        }
    }
}

impl ChatResponse for AzureOpenAIChatResponse {
    fn text(&self) -> Option<String> {
        self.choices.first().and_then(|c| c.message.content.clone())
    }

    fn tool_calls(&self) -> Option<Vec<ToolCall>> {
        self.choices
            .first()
            .and_then(|c| c.message.tool_calls.clone())
    }
}

impl std::fmt::Display for AzureOpenAIChatResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Some(choice) = self.choices.first() else {
            return Ok(());
        };
        match (&choice.message.content, &choice.message.tool_calls) {
            (Some(content), Some(tool_calls)) => {
                for tool_call in tool_calls {
                    write!(f, "{tool_call}")?;
                }
                write!(f, "{content}")
            }
            (Some(content), None) => write!(f, "{content}"),
            (None, Some(tool_calls)) => {
                for tool_call in tool_calls {
                    write!(f, "{tool_call}")?;
                }
                Ok(())
            }
            (None, None) => Ok(()),
        }
    }
}

impl AzureOpenAI {
    /// Creates a new OpenAI client with the specified configuration.
    ///
    /// # Arguments
    ///
    /// * `api_key` - OpenAI API key
    /// * `model` - Model to use (defaults to the deployment ID)
    /// * `max_tokens` - Maximum tokens to generate
    /// * `temperature` - Sampling temperature
    /// * `timeout_seconds` - Request timeout in seconds
    /// * `system` - System prompt
    /// * `stream` - Whether to stream responses
    /// * `top_p` - Top-p sampling parameter
    /// * `top_k` - Top-k sampling parameter
    /// * `embedding_encoding_format` - Format for embedding outputs
    /// * `embedding_dimensions` - Dimensions for embedding vectors
    /// * `tools` - Function tools that the model can use
    /// * `tool_choice` - Determines how the model uses tools
    /// * `reasoning_effort` - Reasoning effort level
    /// * `json_schema` - JSON schema for structured output
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        api_key: impl Into<String>,
        api_version: Option<String>,
        deployment_id: impl Into<String>,
        endpoint: impl Into<String>,
        model: Option<String>,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
        timeout_seconds: Option<u64>,
        system: Option<String>,
        top_p: Option<f32>,
        top_k: Option<u32>,
        embedding_encoding_format: Option<String>,
        embedding_dimensions: Option<u32>,
        tools: Option<Vec<Tool>>,
        tool_choice: Option<ToolChoice>,
        reasoning_effort: Option<String>,
        json_schema: Option<StructuredOutputFormat>,
    ) -> Self {
        let mut builder = Client::builder();
        if let Some(sec) = timeout_seconds {
            builder = builder.timeout(std::time::Duration::from_secs(sec));
        }
        Self::with_client(
            builder.build().expect("Failed to build reqwest Client"),
            api_key,
            api_version,
            deployment_id,
            endpoint,
            model,
            max_tokens,
            temperature,
            timeout_seconds,
            system,
            top_p,
            top_k,
            embedding_encoding_format,
            embedding_dimensions,
            tools,
            tool_choice,
            reasoning_effort,
            json_schema,
        )
    }

    /// Creates a new Azure OpenAI client with a custom HTTP client.
    #[allow(clippy::too_many_arguments)]
    pub fn with_client(
        client: Client,
        api_key: impl Into<String>,
        api_version: Option<String>,
        deployment_id: impl Into<String>,
        endpoint: impl Into<String>,
        model: Option<String>,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
        timeout_seconds: Option<u64>,
        system: Option<String>,
        top_p: Option<f32>,
        top_k: Option<u32>,
        embedding_encoding_format: Option<String>,
        embedding_dimensions: Option<u32>,
        tools: Option<Vec<Tool>>,
        tool_choice: Option<ToolChoice>,
        reasoning_effort: Option<String>,
        json_schema: Option<StructuredOutputFormat>,
    ) -> Self {
        let endpoint = endpoint.into();
        let deployment_id = deployment_id.into();

        Self {
            config: Arc::new(AzureOpenAIConfig {
                api_key: api_key.into(),
                api_version,
                base_url: Url::parse(&format!("{endpoint}/openai/v1/"))
                    .expect("Failed to parse base Url"),
                endpoint: Url::parse(&format!("{}/", endpoint.trim_end_matches('/')))
                    .expect("Failed to parse endpoint Url"),
                model: model.unwrap_or(deployment_id),
                max_tokens,
                temperature,
                system,
                timeout_seconds,
                top_p,
                top_k,
                tools,
                tool_choice,
                embedding_encoding_format,
                embedding_dimensions,
                reasoning_effort,
                json_schema,
            }),
            client,
        }
    }

    pub fn api_key(&self) -> &str {
        &self.config.api_key
    }

    pub fn api_version(&self) -> &Option<String> {
        &self.config.api_version
    }

    pub fn base_url(&self) -> &Url {
        &self.config.base_url
    }

    pub fn endpoint(&self) -> &Url {
        &self.config.endpoint
    }

    pub fn model(&self) -> &str {
        &self.config.model
    }

    pub fn max_tokens(&self) -> Option<u32> {
        self.config.max_tokens
    }

    pub fn temperature(&self) -> Option<f32> {
        self.config.temperature
    }

    pub fn timeout_seconds(&self) -> Option<u64> {
        self.config.timeout_seconds
    }

    pub fn system(&self) -> Option<&str> {
        self.config.system.as_deref()
    }

    pub fn top_p(&self) -> Option<f32> {
        self.config.top_p
    }

    pub fn top_k(&self) -> Option<u32> {
        self.config.top_k
    }

    pub fn tools(&self) -> Option<&[Tool]> {
        self.config.tools.as_deref()
    }

    pub fn tool_choice(&self) -> Option<&ToolChoice> {
        self.config.tool_choice.as_ref()
    }

    pub fn embedding_encoding_format(&self) -> Option<&str> {
        self.config.embedding_encoding_format.as_deref()
    }

    pub fn embedding_dimensions(&self) -> Option<u32> {
        self.config.embedding_dimensions
    }

    pub fn reasoning_effort(&self) -> Option<&str> {
        self.config.reasoning_effort.as_deref()
    }

    pub fn json_schema(&self) -> Option<&StructuredOutputFormat> {
        self.config.json_schema.as_ref()
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Embed 1..=96 texts in one call through the model inference route, with the
    /// configured model as deployment.
    pub async fn embed_batch_request(
        &self,
        request: EmbeddingBatchRequest,
    ) -> Result<EmbeddingBatchResponse, LLMError> {
        let expected = request.inputs.len();
        if expected == 0 || expected > COHERE_EMBED_MAX_INPUTS {
            return Err(LLMError::InvalidRequest(format!(
                "cohere embed takes 1..={COHERE_EMBED_MAX_INPUTS} texts"
            )));
        }
        let mut url = self
            .config
            .endpoint
            .join("models/embeddings")
            .map_err(|e| LLMError::HttpError(e.to_string()))?;
        url.query_pairs_mut()
            .append_pair("api-version", MODELS_API_VERSION);
        let body = ModelsEmbeddingRequest {
            model: &self.config.model,
            input: &request.inputs,
            input_type: request.input_type.as_deref().map(azure_input_type),
        };

        let mut response: ModelsEmbeddingResponse = self.post_json(url, &body).await?;
        response.data.sort_by_key(|d| d.index);
        if response.data.len() != expected
            || response.data.iter().enumerate().any(|(i, d)| d.index != i)
        {
            return Err(LLMError::ProviderError(format!(
                "Expected one embedding per input ({expected}), got indices {:?}",
                response.data.iter().map(|d| d.index).collect::<Vec<_>>()
            )));
        }

        Ok(EmbeddingBatchResponse {
            embeddings: response.data.into_iter().map(|d| d.embedding).collect(),
            prompt_tokens: response.usage.map(|u| u.prompt_tokens),
        })
    }

    /// Rank 1..=1000 documents against a query through the Cohere provider route,
    /// with the configured model as deployment.
    pub async fn rerank_request(&self, request: RerankRequest) -> Result<RerankResponse, LLMError> {
        if request.documents.is_empty() || request.documents.len() > COHERE_RERANK_MAX_DOCUMENTS {
            return Err(LLMError::InvalidRequest(format!(
                "cohere rerank takes 1..={COHERE_RERANK_MAX_DOCUMENTS} documents"
            )));
        }
        let url = self
            .config
            .endpoint
            .join("providers/cohere/v2/rerank")
            .map_err(|e| LLMError::HttpError(e.to_string()))?;
        let body = CohereRerankBody {
            model: &self.config.model,
            query: &request.query,
            documents: &request.documents,
            top_n: request.top_n,
        };

        let mut response: CohereRerankResponse = self.post_json(url, &body).await?;
        response
            .results
            .sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
        Ok(RerankResponse {
            results: response.results,
        })
    }

    async fn post_json<T: serde::de::DeserializeOwned>(
        &self,
        url: Url,
        body: &impl Serialize,
    ) -> Result<T, LLMError> {
        if self.config.api_key.is_empty() {
            return Err(LLMError::AuthError("Missing Azure OpenAI API key".into()));
        }
        let response = self
            .client
            .post(url)
            .header("api-key", &self.config.api_key)
            .json(body)
            .send()
            .await?;
        if !response.status().is_success() {
            return Err(upstream_status_error("Azure API", response).await);
        }
        let text = response.text().await?;
        serde_json::from_str(&text).map_err(|e| LLMError::ResponseFormatError {
            message: format!("Failed to decode Azure API response: {e}"),
            raw_response: text,
        })
    }
}

#[cfg(feature = "azure_openai")]
fn parse_azure_sse_chunk_with_tools(
    event: &str,
    tool_states: &mut HashMap<usize, AzureToolUseState>,
) -> Result<Vec<StreamChunk>, LLMError> {
    let mut results = Vec::new();

    for line in event.lines() {
        let line = line.trim();
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };

        if data == "[DONE]" {
            finish_azure_tool_calls(&mut results, tool_states);
            results.push(StreamChunk::Done {
                stop_reason: "end_turn".to_string(),
            });
            return Ok(results);
        }

        if let Ok(chunk) = serde_json::from_str::<AzureToolStreamChunk>(data) {
            for choice in &chunk.choices {
                if let Some(content) = &choice.delta.content {
                    if !content.is_empty() {
                        results.push(StreamChunk::Text(content.clone()));
                    }
                }

                if let Some(tool_calls) = &choice.delta.tool_calls {
                    for tc in tool_calls {
                        let index = tc.index.unwrap_or(0);
                        let state = tool_states.entry(index).or_default();

                        if let Some(id) = &tc.id {
                            state.id = id.clone();
                        }
                        if let Some(name) = &tc.function.name {
                            state.name = name.clone();
                            if !state.started {
                                state.started = true;
                                results.push(StreamChunk::ToolUseStart {
                                    index,
                                    id: state.id.clone(),
                                    name: state.name.clone(),
                                });
                            }
                        }

                        if !tc.function.arguments.is_empty() {
                            state.arguments_buffer.push_str(&tc.function.arguments);
                            results.push(StreamChunk::ToolUseInputDelta {
                                index,
                                partial_json: tc.function.arguments.clone(),
                            });
                        }
                    }
                }

                if let Some(finish_reason) = &choice.finish_reason {
                    finish_azure_tool_calls(&mut results, tool_states);
                    let stop_reason = match finish_reason.as_str() {
                        "tool_calls" => "tool_use",
                        "stop" => "end_turn",
                        other => other,
                    };
                    results.push(StreamChunk::Done {
                        stop_reason: stop_reason.to_string(),
                    });
                }
            }
        }
    }

    Ok(results)
}

#[cfg(feature = "azure_openai")]
fn finish_azure_tool_calls(
    results: &mut Vec<StreamChunk>,
    tool_states: &mut HashMap<usize, AzureToolUseState>,
) {
    for (index, state) in tool_states.drain() {
        if state.started {
            results.push(StreamChunk::ToolUseComplete {
                index,
                tool_call: ToolCall {
                    id: state.id,
                    call_type: "function".to_string(),
                    function: FunctionCall {
                        name: state.name,
                        arguments: state.arguments_buffer,
                    },
                },
            });
        }
    }
}

#[cfg(feature = "azure_openai")]
fn create_azure_sse_stream_with_tools(
    response: reqwest::Response,
) -> std::pin::Pin<Box<dyn Stream<Item = Result<StreamChunk, LLMError>> + Send>> {
    let bytes_stream = response.bytes_stream();
    let stream = bytes_stream
        .scan(
            (
                String::new(),
                HashMap::<usize, AzureToolUseState>::new(),
                crate::chat::SseLineBuffer::default(),
            ),
            |(event_buffer, tool_states, lines), chunk| {
                let results = match chunk {
                    Ok(bytes) => {
                        let mut results = Vec::new();
                        for line in lines.push(&bytes) {
                            let line = line.trim_end();
                            if line.is_empty() {
                                if !event_buffer.is_empty() {
                                    match parse_azure_sse_chunk_with_tools(
                                        event_buffer,
                                        tool_states,
                                    ) {
                                        Ok(chunks) => results.extend(chunks.into_iter().map(Ok)),
                                        Err(e) => results.push(Err(e)),
                                    }
                                    event_buffer.clear();
                                }
                            } else {
                                event_buffer.push_str(line);
                                event_buffer.push('\n');
                            }
                        }
                        results
                    }
                    Err(e) => vec![Err(LLMError::HttpError(e.to_string()))],
                };
                futures::future::ready(Some(results))
            },
        )
        .flat_map(futures::stream::iter);
    Box::pin(stream)
}

const AUDIO_UNSUPPORTED: &str = "Audio messages are not supported by Azure OpenAI chat";

#[async_trait]
impl ChatProvider for AzureOpenAI {
    /// Sends a chat request to OpenAI's API.
    ///
    /// # Arguments
    ///
    /// * `messages` - Slice of chat messages representing the conversation
    /// * `tools` - Optional slice of tools to use in the chat
    /// # Returns
    ///
    /// The model's response text or an error
    async fn chat_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
    ) -> Result<Box<dyn ChatResponse>, LLMError> {
        crate::chat::ensure_no_audio(messages, AUDIO_UNSUPPORTED)?;
        if self.config.api_key.is_empty() {
            return Err(LLMError::AuthError(
                "Missing Azure OpenAI API key".to_string(),
            ));
        }

        let mut openai_msgs: Vec<AzureOpenAIChatMessage> = vec![];

        for msg in messages {
            if let MessageType::ToolResult(ref results) = msg.message_type {
                for result in results {
                    openai_msgs.push(
                        // Clone strings to own them
                        AzureOpenAIChatMessage {
                            role: "tool",
                            tool_call_id: Some(result.id.clone()),
                            tool_calls: None,
                            content: Some(Right(result.function.arguments.clone())),
                        },
                    );
                }
            } else {
                openai_msgs.push(msg.into())
            }
        }

        if let Some(system) = &self.config.system {
            openai_msgs.insert(
                0,
                AzureOpenAIChatMessage {
                    role: "system",
                    content: Some(Left(vec![AzureMessageContent {
                        message_type: Some("text"),
                        text: Some(system),
                        image_url: None,
                        tool_call_id: None,
                        tool_output: None,
                    }])),
                    tool_calls: None,
                    tool_call_id: None,
                },
            );
        }

        // Build the response format object
        let response_format: Option<OpenAIResponseFormat> =
            self.config.json_schema.clone().map(|s| s.into());

        let request_tools = tools
            .map(|t| t.to_vec())
            .or_else(|| self.config.tools.clone());
        let request_tool_choice = if request_tools.is_some() {
            self.config.tool_choice.clone()
        } else {
            None
        };

        let body = AzureOpenAIChatRequest {
            model: &self.config.model,
            messages: openai_msgs,
            max_tokens: self.config.max_tokens,
            temperature: self.config.temperature,
            stream: false,
            top_p: self.config.top_p,
            top_k: self.config.top_k,
            tools: request_tools,
            tool_choice: request_tool_choice,
            reasoning_effort: self.config.reasoning_effort.clone(),
            response_format,
        };

        if log::log_enabled!(log::Level::Trace) {
            if let Ok(json) = serde_json::to_string(&body) {
                log::trace!("Azure OpenAI request payload: {}", json);
            }
        }

        let mut url = self
            .config
            .base_url
            .join("chat/completions")
            .map_err(|e| LLMError::HttpError(e.to_string()))?;

        if let Some(api_version) = &self.config.api_version {
            url.query_pairs_mut()
                .append_pair("api-version", api_version);
        }

        log::info!("Azure OpenAI HTTP Request {}", url);
        let mut request = self
            .client
            .post(url)
            .header("api-key", &self.config.api_key)
            .json(&body);

        if let Some(timeout) = self.config.timeout_seconds {
            request = request.timeout(std::time::Duration::from_secs(timeout));
        }

        // Send the request
        let response = request.send().await?;

        log::debug!("Azure OpenAI HTTP status: {}", response.status());

        // If we got a non-200 response, let's get the error details
        if !response.status().is_success() {
            return Err(upstream_status_error("Azure OpenAI API", response).await);
        }

        // Parse the successful response
        let resp_text = response.text().await?;
        let json_resp: Result<AzureOpenAIChatResponse, serde_json::Error> =
            serde_json::from_str(&resp_text);

        match json_resp {
            Ok(response) => Ok(Box::new(response)),
            Err(e) => Err(LLMError::ResponseFormatError {
                message: format!("Failed to decode Azure OpenAI API response: {e}"),
                raw_response: resp_text,
            }),
        }
    }

    async fn chat(&self, messages: &[ChatMessage]) -> Result<Box<dyn ChatResponse>, LLMError> {
        self.chat_with_tools(messages, None).await
    }

    async fn chat_stream(
        &self,
        messages: &[ChatMessage],
    ) -> Result<
        std::pin::Pin<Box<dyn futures::Stream<Item = Result<String, LLMError>> + Send>>,
        LLMError,
    > {
        let struct_stream = self.chat_stream_struct(messages).await?;
        let content_stream = struct_stream.filter_map(|result| async move {
            match result {
                Ok(stream_response) => {
                    if let Some(choice) = stream_response.choices.first() {
                        if let Some(content) = &choice.delta.content {
                            if !content.is_empty() {
                                return Some(Ok(content.clone()));
                            }
                        }
                    }
                    None
                }
                Err(e) => Some(Err(e)),
            }
        });
        Ok(Box::pin(content_stream))
    }

    async fn chat_stream_struct(
        &self,
        messages: &[ChatMessage],
    ) -> Result<
        std::pin::Pin<Box<dyn futures::Stream<Item = Result<StreamResponse, LLMError>> + Send>>,
        LLMError,
    > {
        use crate::providers::openai_compatible::create_sse_stream;

        crate::chat::ensure_no_audio(messages, AUDIO_UNSUPPORTED)?;
        if self.config.api_key.is_empty() {
            return Err(LLMError::AuthError(
                "Missing Azure OpenAI API key".to_string(),
            ));
        }

        let mut openai_msgs: Vec<AzureOpenAIChatMessage> = vec![];

        for msg in messages {
            if let MessageType::ToolResult(ref results) = msg.message_type {
                for result in results {
                    openai_msgs.push(AzureOpenAIChatMessage {
                        role: "tool",
                        tool_call_id: Some(result.id.clone()),
                        tool_calls: None,
                        content: Some(either::Right(result.function.arguments.clone())),
                    });
                }
            } else {
                openai_msgs.push(msg.into())
            }
        }

        if let Some(system) = &self.config.system {
            openai_msgs.insert(
                0,
                AzureOpenAIChatMessage {
                    role: "system",
                    content: Some(either::Left(vec![AzureMessageContent {
                        message_type: Some("text"),
                        text: Some(system),
                        image_url: None,
                        tool_call_id: None,
                        tool_output: None,
                    }])),
                    tool_calls: None,
                    tool_call_id: None,
                },
            );
        }

        let response_format: Option<OpenAIResponseFormat> =
            self.config.json_schema.clone().map(|s| s.into());

        let request_tools = self.config.tools.clone();
        let request_tool_choice = if request_tools.is_some() {
            self.config.tool_choice.clone()
        } else {
            None
        };

        let body = AzureOpenAIChatRequest {
            model: &self.config.model,
            messages: openai_msgs,
            max_tokens: self.config.max_tokens,
            temperature: self.config.temperature,
            stream: true,
            top_p: self.config.top_p,
            top_k: self.config.top_k,
            tools: request_tools,
            tool_choice: request_tool_choice,
            reasoning_effort: self.config.reasoning_effort.clone(),
            response_format,
        };

        if log::log_enabled!(log::Level::Trace) {
            if let Ok(json) = serde_json::to_string(&body) {
                log::trace!("Azure OpenAI stream request payload: {}", json);
            }
        }

        let mut url = self
            .config
            .base_url
            .join("chat/completions")
            .map_err(|e| LLMError::HttpError(e.to_string()))?;

        if let Some(api_version) = &self.config.api_version {
            url.query_pairs_mut()
                .append_pair("api-version", api_version);
        }

        log::info!("Azure OpenAI stream HTTP Request {}", url);
        let mut request = self
            .client
            .post(url)
            .header("api-key", &self.config.api_key)
            .json(&body);

        if let Some(timeout) = self.config.timeout_seconds {
            request = request.timeout(std::time::Duration::from_secs(timeout));
        }

        let response = request.send().await?;
        log::debug!("Azure OpenAI stream HTTP status: {}", response.status());

        if !response.status().is_success() {
            return Err(upstream_status_error("Azure OpenAI API", response).await);
        }

        Ok(create_sse_stream(response, false))
    }

    async fn chat_stream_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
    ) -> Result<
        std::pin::Pin<Box<dyn futures::Stream<Item = Result<StreamChunk, LLMError>> + Send>>,
        LLMError,
    > {
        crate::chat::ensure_no_audio(messages, AUDIO_UNSUPPORTED)?;
        if self.config.api_key.is_empty() {
            return Err(LLMError::AuthError(
                "Missing Azure OpenAI API key".to_string(),
            ));
        }

        let mut openai_msgs: Vec<AzureOpenAIChatMessage> = vec![];

        for msg in messages {
            if let MessageType::ToolResult(ref results) = msg.message_type {
                for result in results {
                    openai_msgs.push(AzureOpenAIChatMessage {
                        role: "tool",
                        tool_call_id: Some(result.id.clone()),
                        tool_calls: None,
                        content: Some(either::Right(result.function.arguments.clone())),
                    });
                }
            } else {
                openai_msgs.push(msg.into())
            }
        }

        if let Some(system) = &self.config.system {
            openai_msgs.insert(
                0,
                AzureOpenAIChatMessage {
                    role: "system",
                    content: Some(either::Left(vec![AzureMessageContent {
                        message_type: Some("text"),
                        text: Some(system),
                        image_url: None,
                        tool_call_id: None,
                        tool_output: None,
                    }])),
                    tool_calls: None,
                    tool_call_id: None,
                },
            );
        }

        let response_format: Option<OpenAIResponseFormat> =
            self.config.json_schema.clone().map(|s| s.into());

        let effective_tools = tools
            .map(|t| t.to_vec())
            .or_else(|| self.config.tools.clone());
        let request_tool_choice = if effective_tools.is_some() {
            self.config.tool_choice.clone()
        } else {
            None
        };

        let body = AzureOpenAIChatRequest {
            model: &self.config.model,
            messages: openai_msgs,
            max_tokens: self.config.max_tokens,
            temperature: self.config.temperature,
            stream: true,
            top_p: self.config.top_p,
            top_k: self.config.top_k,
            tools: effective_tools,
            tool_choice: request_tool_choice,
            reasoning_effort: self.config.reasoning_effort.clone(),
            response_format,
        };

        let mut url = self
            .config
            .base_url
            .join("chat/completions")
            .map_err(|e| LLMError::HttpError(e.to_string()))?;

        if let Some(api_version) = &self.config.api_version {
            url.query_pairs_mut()
                .append_pair("api-version", api_version);
        }

        let mut request = self
            .client
            .post(url)
            .header("api-key", &self.config.api_key)
            .json(&body);

        if let Some(timeout) = self.config.timeout_seconds {
            request = request.timeout(std::time::Duration::from_secs(timeout));
        }

        let response = request.send().await?;

        if !response.status().is_success() {
            return Err(upstream_status_error("Azure OpenAI API", response).await);
        }

        Ok(create_azure_sse_stream_with_tools(response))
    }
}

#[async_trait]
impl CompletionProvider for AzureOpenAI {
    /// Sends a completion request to OpenAI's API.
    ///
    /// Currently not implemented.
    async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse, LLMError> {
        Ok(CompletionResponse {
            text: "OpenAI completion not implemented.".into(),
        })
    }
}

#[cfg(feature = "azure_openai")]
#[async_trait]
impl EmbeddingProvider for AzureOpenAI {
    async fn embed(&self, input: Vec<String>) -> Result<Vec<Vec<f32>>, LLMError> {
        if self.config.api_key.is_empty() {
            return Err(LLMError::AuthError("Missing OpenAI API key".into()));
        }

        let emb_format = self
            .config
            .embedding_encoding_format
            .clone()
            .unwrap_or_else(|| "float".to_string());

        let body = OpenAIEmbeddingRequest {
            model: self.config.model.clone(),
            input,
            encoding_format: Some(emb_format),
            dimensions: self.config.embedding_dimensions,
        };

        let mut url = self
            .config
            .base_url
            .join("embeddings")
            .map_err(|e| LLMError::HttpError(e.to_string()))?;

        if let Some(api_version) = &self.config.api_version {
            url.query_pairs_mut()
                .append_pair("api-version", api_version);
        }

        let resp = self
            .client
            .post(url)
            .header("api-key", &self.config.api_key)
            .json(&body)
            .send()
            .await?
            .error_for_status()?;

        let json_resp: OpenAIEmbeddingResponse = resp.json().await?;

        let embeddings = json_resp.data.into_iter().map(|d| d.embedding).collect();
        Ok(embeddings)
    }
}

impl LLMProvider for AzureOpenAI {
    fn tools(&self) -> Option<&[Tool]> {
        self.config.tools.as_deref()
    }
}

#[async_trait]
impl SpeechToTextProvider for AzureOpenAI {
    async fn transcribe(&self, _audio: Vec<u8>) -> Result<String, LLMError> {
        Err(LLMError::ProviderError(
            "Azure OpenAI does not implement speech to text endpoint yet.".into(),
        ))
    }
}

#[async_trait]
impl TextToSpeechProvider for AzureOpenAI {
    async fn speech(&self, _text: &str) -> Result<Vec<u8>, LLMError> {
        Err(LLMError::ProviderError(
            "Text to speech not supported".to_string(),
        ))
    }
}

#[async_trait]
impl ModelsProvider for AzureOpenAI {
    async fn list_models(
        &self,
        _request: Option<&ModelListRequest>,
    ) -> Result<Box<dyn ModelListResponse>, LLMError> {
        if self.config.api_key.is_empty() {
            return Err(LLMError::AuthError(
                "Missing Azure OpenAI API key".to_string(),
            ));
        }

        let mut url = self
            .config
            .base_url
            .join("models")
            .map_err(|e| LLMError::HttpError(e.to_string()))?;

        if let Some(api_version) = &self.config.api_version {
            url.query_pairs_mut()
                .append_pair("api-version", api_version);
        }

        let mut request = self.client.get(url).header("api-key", &self.config.api_key);

        if let Some(timeout) = self.config.timeout_seconds {
            request = request.timeout(std::time::Duration::from_secs(timeout));
        }

        let resp = request.send().await?.error_for_status()?;
        let result = StandardModelListResponse {
            inner: resp.json().await?,
            backend: LLMBackend::AzureOpenAI,
        };
        Ok(Box::new(result))
    }
}

#[cfg(all(test, feature = "azure_openai"))]
mod tests {
    use super::*;
    use reqwest::Client;

    #[test]
    fn parse_azure_stream_tool_only_deltas() {
        let mut tool_states = HashMap::new();

        let start = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_abc123","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}"#;
        let chunks = parse_azure_sse_chunk_with_tools(start, &mut tool_states).unwrap();
        assert!(matches!(
            &chunks[0],
            StreamChunk::ToolUseStart { index: 0, id, name }
            if id == "call_abc123" && name == "get_weather"
        ));

        let delta = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":null}]}"#;
        let chunks = parse_azure_sse_chunk_with_tools(delta, &mut tool_states).unwrap();
        assert!(matches!(
            &chunks[0],
            StreamChunk::ToolUseInputDelta { index: 0, partial_json }
            if partial_json == "{\"city\":\"Paris\"}"
        ));

        let finish = r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#;
        let chunks = parse_azure_sse_chunk_with_tools(finish, &mut tool_states).unwrap();
        assert_eq!(chunks.len(), 2);
        assert!(matches!(
            &chunks[0],
            StreamChunk::ToolUseComplete { index: 0, tool_call }
            if tool_call.id == "call_abc123"
                && tool_call.function.name == "get_weather"
                && tool_call.function.arguments == "{\"city\":\"Paris\"}"
        ));
        assert!(matches!(
            &chunks[1],
            StreamChunk::Done { stop_reason } if stop_reason == "tool_use"
        ));
    }

    #[test]
    fn falls_back_to_deployment_id_when_model_is_unset() {
        let client = AzureOpenAI::with_client(
            Client::new(),
            "test-key",
            Some("2024-10-21".to_string()),
            "my-deployment",
            "https://example.openai.azure.com",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );

        assert_eq!(client.config.model, "my-deployment");
    }

    fn foundry_client(endpoint: &str, model: &str) -> AzureOpenAI {
        AzureOpenAI::with_client(
            Client::new(),
            "test-key",
            None,
            model,
            endpoint,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    #[test]
    fn maps_cohere_input_types_to_azure_names() {
        assert_eq!(azure_input_type("search_query"), "query");
        assert_eq!(azure_input_type("search_document"), "document");
        assert_eq!(azure_input_type("text"), "text");
    }

    #[tokio::test]
    async fn chat_with_tools_sends_reasoning_effort_none() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", mockito::Matcher::Regex("chat/completions$".into()))
            .match_body(mockito::Matcher::PartialJson(serde_json::json!({
                "reasoning_effort": "none",
                "tools": [{"type": "function", "function": {"name": "get_weather"}}]
            })))
            .with_body(r#"{"choices":[{"message":{"role":"assistant","content":"ok"}}]}"#)
            .create_async()
            .await;
        let client = crate::builder::LLMBuilder::new()
            .backend(crate::builder::LLMBackend::AzureOpenAI)
            .api_key("test-key")
            .base_url(server.url())
            .deployment_id("gpt-6-luna")
            .reasoning_effort(crate::chat::ReasoningEffort::High)
            .reasoning_effort_none()
            .build()
            .unwrap();
        let tool = Tool {
            tool_type: "function".to_string(),
            function: crate::chat::FunctionTool {
                name: "get_weather".to_string(),
                description: "Weather for a city".to_string(),
                parameters: serde_json::json!({"type": "object", "properties": {}}),
            },
            cache_control: None,
        };

        client
            .chat_with_tools(
                &[ChatMessage::user().content("weather?").build()],
                Some(&[tool]),
            )
            .await
            .unwrap();

        mock.assert_async().await;
    }

    #[tokio::test]
    async fn embed_batch_posts_model_inference_route_and_orders_by_index() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", "/models/embeddings")
            .match_query(mockito::Matcher::UrlEncoded(
                "api-version".into(),
                "2024-05-01-preview".into(),
            ))
            .match_header("api-key", "test-key")
            .match_body(mockito::Matcher::Json(serde_json::json!({
                "model": "Cohere-embed-v3-multilingual",
                "input": ["a", "b"],
                "input_type": "query"
            })))
            .with_body(
                r#"{"data":[{"embedding":[2.0],"index":1},{"embedding":[1.0],"index":0}],"usage":{"prompt_tokens":7}}"#,
            )
            .create_async()
            .await;

        let response = foundry_client(&server.url(), "Cohere-embed-v3-multilingual")
            .embed_batch_request(EmbeddingBatchRequest {
                inputs: vec!["a".into(), "b".into()],
                input_type: Some("search_query".into()),
            })
            .await
            .unwrap();

        mock.assert_async().await;
        assert_eq!(response.embeddings, vec![vec![1.0], vec![2.0]]);
        assert_eq!(response.prompt_tokens, Some(7));
    }

    #[tokio::test]
    async fn embed_batch_omits_absent_input_type() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", "/models/embeddings")
            .match_query(mockito::Matcher::Any)
            .match_body(mockito::Matcher::Json(serde_json::json!({
                "model": "m",
                "input": ["a"]
            })))
            .with_body(r#"{"data":[{"embedding":[1.0],"index":0}]}"#)
            .create_async()
            .await;

        let response = foundry_client(&server.url(), "m")
            .embed_batch_request(EmbeddingBatchRequest {
                inputs: vec!["a".into()],
                input_type: None,
            })
            .await
            .unwrap();

        mock.assert_async().await;
        assert_eq!(response.prompt_tokens, None);
    }

    #[tokio::test]
    async fn embed_batch_rejects_missing_vectors() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/models/embeddings")
            .match_query(mockito::Matcher::Any)
            .with_body(r#"{"data":[{"embedding":[1.0],"index":0}]}"#)
            .create_async()
            .await;

        let result = foundry_client(&server.url(), "m")
            .embed_batch_request(EmbeddingBatchRequest {
                inputs: vec!["a".into(), "b".into()],
                input_type: None,
            })
            .await;

        assert!(matches!(result, Err(LLMError::ProviderError(_))));
    }

    #[tokio::test]
    async fn embed_batch_rejects_empty_and_over_96_inputs() {
        let client = foundry_client("http://127.0.0.1:9", "m");
        for inputs in [vec![], vec!["x".to_string(); 97]] {
            let result = client
                .embed_batch_request(EmbeddingBatchRequest {
                    inputs,
                    input_type: None,
                })
                .await;
            assert!(matches!(result, Err(LLMError::InvalidRequest(_))));
        }
    }

    #[tokio::test]
    async fn embed_batch_surfaces_error_status() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/models/embeddings")
            .match_query(mockito::Matcher::Any)
            .with_status(429)
            .with_header("retry-after-ms", "1500")
            .with_header("x-ratelimit-remaining-tokens", "0")
            .with_body(r#"{"error":{"code":"429","message":"slow down"}}"#)
            .create_async()
            .await;

        let result = foundry_client(&server.url(), "m")
            .embed_batch_request(EmbeddingBatchRequest {
                inputs: vec!["a".into()],
                input_type: None,
            })
            .await;

        let Err(LLMError::UpstreamStatus {
            status,
            rate_limit,
            body,
            ..
        }) = result
        else {
            panic!("expected UpstreamStatus, got {result:?}");
        };
        assert_eq!(status, 429);
        assert!(body.contains("slow down"));
        assert_eq!(
            rate_limit.retry_after,
            Some(std::time::Duration::from_millis(1500))
        );
        assert_eq!(rate_limit.remaining_tokens, Some(0));
        assert_eq!(rate_limit.provider_code.as_deref(), Some("429"));
    }

    #[tokio::test]
    async fn chat_429_keeps_status_and_rate_limit_headers() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", mockito::Matcher::Regex("chat/completions$".into()))
            .with_status(429)
            .with_header("retry-after", "20")
            .with_header("x-ratelimit-remaining-requests", "0")
            .with_body(r#"{"error":{"code":"RateLimitReached"}}"#)
            .create_async()
            .await;
        let client = crate::builder::LLMBuilder::new()
            .backend(crate::builder::LLMBackend::AzureOpenAI)
            .api_key("test-key")
            .base_url(server.url())
            .deployment_id("gpt-6-luna")
            .build()
            .unwrap();

        let err = client
            .chat(&[ChatMessage::user().content("hi").build()])
            .await
            .unwrap_err();

        let LLMError::UpstreamStatus {
            status, rate_limit, ..
        } = &err
        else {
            panic!("expected UpstreamStatus, got {err:?}");
        };
        assert_eq!(*status, 429);
        assert_eq!(
            rate_limit.retry_after,
            Some(std::time::Duration::from_secs(20))
        );
        assert_eq!(rate_limit.remaining_requests, Some(0));
        assert_eq!(
            rate_limit.provider_code.as_deref(),
            Some("RateLimitReached")
        );
        // The text callers already parse stays the same.
        assert!(err
            .to_string()
            .starts_with("Response format error: Azure OpenAI API returned error status: 429"));
    }

    #[tokio::test]
    async fn rerank_posts_cohere_route_and_returns_best_first() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", "/providers/cohere/v2/rerank")
            .match_header("api-key", "test-key")
            .match_body(mockito::Matcher::Json(serde_json::json!({
                "model": "Cohere-rerank-v4.0-fast",
                "query": "q",
                "documents": ["a", "b"],
                "top_n": 2
            })))
            .with_body(
                r#"{"id":"x","results":[{"index":0,"relevance_score":0.1},{"index":1,"relevance_score":0.9}]}"#,
            )
            .create_async()
            .await;

        let response = foundry_client(&format!("{}/", server.url()), "Cohere-rerank-v4.0-fast")
            .rerank_request(RerankRequest {
                query: "q".into(),
                documents: vec!["a".into(), "b".into()],
                top_n: Some(2),
            })
            .await
            .unwrap();

        mock.assert_async().await;
        assert_eq!(
            response.results,
            vec![
                RerankResult {
                    index: 1,
                    relevance_score: 0.9
                },
                RerankResult {
                    index: 0,
                    relevance_score: 0.1
                },
            ]
        );
    }

    #[tokio::test]
    async fn rerank_rejects_empty_and_over_1000_documents() {
        let client = foundry_client("http://127.0.0.1:9", "m");
        for documents in [vec![], vec!["d".to_string(); 1001]] {
            let result = client
                .rerank_request(RerankRequest {
                    query: "q".into(),
                    documents,
                    top_n: None,
                })
                .await;
            assert!(matches!(result, Err(LLMError::InvalidRequest(_))));
        }
    }
}
