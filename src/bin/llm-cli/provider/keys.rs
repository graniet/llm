use llm::builder::LLMBackend;

pub fn backend_env_key(backend: &LLMBackend) -> Option<&'static str> {
    match backend {
        LLMBackend::OpenAI => Some("OPENAI_API_KEY"),
        LLMBackend::Anthropic => Some("ANTHROPIC_API_KEY"),
        LLMBackend::DeepSeek => Some("DEEPSEEK_API_KEY"),
        LLMBackend::XAI => Some("XAI_API_KEY"),
        LLMBackend::Google => Some("GOOGLE_API_KEY"),
        LLMBackend::Groq => Some("GROQ_API_KEY"),
        LLMBackend::AzureOpenAI => Some("AZURE_OPENAI_API_KEY"),
        LLMBackend::Cohere => Some("COHERE_API_KEY"),
        LLMBackend::Mistral => Some("MISTRAL_API_KEY"),
        LLMBackend::OpenRouter => Some("OPENROUTER_API_KEY"),
        LLMBackend::AimlApi => Some("AIMLAPI_API_KEY"),
        LLMBackend::HuggingFace => Some("HF_TOKEN"),
        LLMBackend::Ollama
        | LLMBackend::Phind
        | LLMBackend::ElevenLabs
        | LLMBackend::AwsBedrock
        | LLMBackend::VertexAI => None,
    }
}

/// Page where a user can create an API key, shown during onboarding.
pub fn backend_key_url(backend: &LLMBackend) -> Option<&'static str> {
    match backend {
        LLMBackend::AimlApi => Some("https://aimlapi.com/app/keys"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aimlapi_key_env_and_url() {
        assert_eq!(
            backend_env_key(&LLMBackend::AimlApi),
            Some("AIMLAPI_API_KEY")
        );
        assert_eq!(
            backend_key_url(&LLMBackend::AimlApi),
            Some("https://aimlapi.com/app/keys")
        );
        assert_eq!(backend_key_url(&LLMBackend::OpenAI), None);
    }
}
