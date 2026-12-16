use ratatui::layout::Rect;
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Text};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::Frame;

use crate::provider::backend_key_url;
use crate::runtime::{OnboardingState, OnboardingStep};

use super::super::theme::Theme;

pub fn render_onboarding(
    frame: &mut Frame<'_>,
    area: Rect,
    state: &OnboardingState,
    theme: &Theme,
) {
    // Clear the area first
    frame.render_widget(Clear, area);

    let title = step_title(state.step);
    let lines = build_lines(state, theme);
    let paragraph = Paragraph::new(Text::from(lines))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(theme.border_focused)
                .style(Style::default().bg(Color::Black))
                .title(format!(" {} ", title)),
        )
        .wrap(Wrap { trim: false });
    frame.render_widget(paragraph, area);
}

fn step_title(step: OnboardingStep) -> &'static str {
    match step {
        OnboardingStep::Welcome => "Welcome",
        OnboardingStep::Provider => "Choose Provider",
        OnboardingStep::ApiKey => "API Key",
        OnboardingStep::Preferences => "Preferences",
        OnboardingStep::Confirm => "Confirm",
    }
}

fn build_lines(state: &OnboardingState, theme: &Theme) -> Vec<Line<'static>> {
    let mut lines = match state.step {
        OnboardingStep::Welcome => welcome_lines(),
        OnboardingStep::Provider => provider_lines(state),
        OnboardingStep::ApiKey => api_key_lines(state),
        OnboardingStep::Preferences => preference_lines(state),
        OnboardingStep::Confirm => confirm_lines(state),
    };
    if let Some(err) = &state.error {
        lines.push(Line::styled(format!("Error: {err}"), theme.error));
    }
    lines
}

fn welcome_lines() -> Vec<Line<'static>> {
    vec![
        Line::from("LLM CLI"),
        Line::from("----------------"),
        Line::from("Welcome! Let's set things up."),
        Line::from("Press Enter to begin."),
    ]
}

fn provider_lines(state: &OnboardingState) -> Vec<Line<'static>> {
    let mut lines = vec![Line::from("Select a provider (Up/Down, Enter):")];
    for (idx, provider) in state.providers.iter().enumerate() {
        let marker = if idx == state.selected { ">" } else { " " };
        lines.push(Line::from(format!("{marker} {}", provider.name)));
    }
    lines
}

fn api_key_lines(state: &OnboardingState) -> Vec<Line<'static>> {
    let selected = state.selected_provider();
    let name = selected
        .map(|provider| provider.name.clone())
        .unwrap_or_else(|| "provider".to_string());
    let masked = if state.api_key.is_empty() {
        "<empty>".to_string()
    } else {
        "*".repeat(state.api_key.len())
    };
    let mut lines = vec![Line::from(format!("Enter API key for {name}:"))];
    if let Some(url) = selected.and_then(|provider| backend_key_url(&provider.backend)) {
        lines.push(Line::from(format!("Get a key at {url}")));
    }
    lines.push(Line::from(masked));
    lines.push(Line::from("Press Enter to continue, Esc to go back."));
    lines
}

fn preference_lines(state: &OnboardingState) -> Vec<Line<'static>> {
    vec![
        Line::from("Preferences:"),
        Line::from(format!("Mode: {:?}", state.mode)),
        Line::from(format!("Theme: {}", state.theme)),
        Line::from("Left/Right mode · Up/Down theme · Enter to continue."),
    ]
}

fn confirm_lines(state: &OnboardingState) -> Vec<Line<'static>> {
    let provider = state
        .selected_provider()
        .map(|p| p.id.as_str().to_string())
        .unwrap_or_else(|| "-".to_string());
    vec![
        Line::from("Ready to go!"),
        Line::from(format!("Provider: {provider}")),
        Line::from(format!("Mode: {:?}", state.mode)),
        Line::from(format!("Theme: {}", state.theme)),
        Line::from("Press Enter to finish."),
    ]
}

#[cfg(test)]
mod tests {
    use llm::builder::LLMBackend;

    use super::*;
    use crate::config::NavigationMode;
    use crate::provider::ProviderId;

    fn state_for(name: &str, backend: LLMBackend) -> OnboardingState {
        let provider = crate::runtime::OnboardingProvider {
            id: ProviderId::new(name.to_lowercase()),
            name: name.to_string(),
            backend,
        };
        let mut state =
            OnboardingState::new(vec![provider], NavigationMode::Simple, "default".into());
        state.step = OnboardingStep::ApiKey;
        state
    }

    fn rendered(lines: &[Line<'_>]) -> Vec<String> {
        lines.iter().map(|line| line.to_string()).collect()
    }

    #[test]
    fn api_key_step_shows_aimlapi_key_url() {
        let state = state_for("AI/ML API", LLMBackend::AimlApi);
        let lines = rendered(&api_key_lines(&state));
        assert_eq!(
            lines,
            vec![
                "Enter API key for AI/ML API:",
                "Get a key at https://aimlapi.com/app/keys",
                "<empty>",
                "Press Enter to continue, Esc to go back.",
            ]
        );
    }

    #[test]
    fn api_key_step_without_url_has_no_hint() {
        let state = state_for("OpenAI", LLMBackend::OpenAI);
        let lines = rendered(&api_key_lines(&state));
        assert!(lines.iter().all(|line| !line.starts_with("Get a key at")));
    }
}
