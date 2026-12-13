mod guards;
mod message;
mod sse;
mod stream;
mod tool;
mod traits;
mod usage;

pub use message::{
    ChatMessage, ChatMessageBuilder, ChatRole, ImageMime, MessageType, ReasoningEffort,
};
pub use stream::{finish_reason_of, StreamChoice, StreamChunk, StreamDelta, StreamResponse};
pub use tool::{
    FunctionTool, ParameterProperty, ParametersSchema, StructuredOutputFormat, Tool, ToolChoice,
};
pub use traits::{ChatProvider, ChatResponse};
pub use usage::{CompletionTokensDetails, PromptTokensDetails, Usage};

pub(crate) use guards::ensure_no_audio;
#[cfg_attr(
    not(any(feature = "anthropic", feature = "xai", feature = "vertex_ai")),
    allow(unused_imports)
)]
pub(crate) use sse::create_sse_stream;
pub(crate) use sse::{create_ndjson_stream, SseLineBuffer};
