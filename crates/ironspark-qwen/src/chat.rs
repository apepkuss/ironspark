//! Qwen chat-template rendering.

use std::fs;
use std::path::Path;

use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;
use minijinja::{context, Environment, Error, ErrorKind};
use serde::{Deserialize, Serialize};

/// Supported chat roles for Qwen ChatML-style prompts.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum QwenChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl QwenChatRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// One text chat message.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct QwenChatMessage {
    role: QwenChatRole,
    content: String,
}

impl QwenChatMessage {
    pub fn new(role: QwenChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(QwenChatRole::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(QwenChatRole::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(QwenChatRole::Assistant, content)
    }

    pub fn tool(content: impl Into<String>) -> Self {
        Self::new(QwenChatRole::Tool, content)
    }

    pub fn role(&self) -> QwenChatRole {
        self.role
    }

    pub fn content(&self) -> &str {
        &self.content
    }
}

/// Controls how a chat prompt is rendered for generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QwenChatTemplateOptions {
    add_generation_prompt: bool,
    enable_thinking: bool,
}

impl QwenChatTemplateOptions {
    pub fn new() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: true,
        }
    }

    pub fn with_add_generation_prompt(mut self, add_generation_prompt: bool) -> Self {
        self.add_generation_prompt = add_generation_prompt;
        self
    }

    pub fn with_enable_thinking(mut self, enable_thinking: bool) -> Self {
        self.enable_thinking = enable_thinking;
        self
    }

    pub fn add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    pub fn enable_thinking(&self) -> bool {
        self.enable_thinking
    }
}

impl Default for QwenChatTemplateOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Chat template parsed from `tokenizer_config.json`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QwenChatTemplate {
    configured_template: Option<String>,
}

impl QwenChatTemplate {
    pub fn from_tokenizer_config_file(path: impl AsRef<Path>) -> Result<Self> {
        let json = fs::read_to_string(path.as_ref()).map_err(|error| {
            RuntimeError::new(format!(
                "failed to read tokenizer config {}: {error}",
                path.as_ref().display()
            ))
        })?;
        Self::from_tokenizer_config_json(&json)
    }

    pub fn from_tokenizer_config_json(json: &str) -> Result<Self> {
        let config = QwenChatTemplateConfig::from_json_str(json)?;
        Ok(Self {
            configured_template: config.chat_template,
        })
    }

    pub fn has_configured_template(&self) -> bool {
        self.configured_template.is_some()
    }

    pub fn render(
        &self,
        messages: &[QwenChatMessage],
        options: QwenChatTemplateOptions,
    ) -> Result<String> {
        validate_messages(messages)?;
        match &self.configured_template {
            Some(template) => render_configured_template(template, messages, options),
            None => render_chatml_fallback(messages, options),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
struct QwenChatTemplateConfig {
    chat_template: Option<String>,
}

impl QwenChatTemplateConfig {
    fn from_json_str(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(|error| {
            RuntimeError::new(format!(
                "failed to parse tokenizer chat template config: {error}"
            ))
            .into()
        })
    }
}

fn validate_messages(messages: &[QwenChatMessage]) -> Result<()> {
    if messages.is_empty() {
        return Err(RuntimeError::new("QwenChatTemplate messages must not be empty").into());
    }
    for (index, message) in messages.iter().enumerate() {
        if message.role == QwenChatRole::System && index != 0 {
            return Err(RuntimeError::new(
                "QwenChatTemplate System message must be at the beginning",
            )
            .into());
        }
    }
    Ok(())
}

fn render_configured_template(
    template: &str,
    messages: &[QwenChatMessage],
    options: QwenChatTemplateOptions,
) -> Result<String> {
    let mut env = Environment::new();
    env.add_function("raise_exception", raise_template_exception);
    env.add_filter("qwen_startswith", qwen_startswith);
    env.add_filter("qwen_endswith", qwen_endswith);
    env.add_filter("qwen_reasoning_content", qwen_reasoning_content);
    env.add_filter("qwen_content_after_think", qwen_content_after_think);
    let template = normalize_qwen_template_for_minijinja(template);
    env.add_template_owned("chat".to_string(), template)
        .map_err(|error| {
            RuntimeError::new(format!("failed to parse Qwen chat template: {error}"))
        })?;
    let template = env.get_template("chat").map_err(|error| {
        RuntimeError::new(format!("failed to load Qwen chat template: {error}"))
    })?;
    let tools = Vec::<serde_json::Value>::new();
    template
        .render(context! {
            messages => messages,
            add_generation_prompt => options.add_generation_prompt,
            enable_thinking => options.enable_thinking,
            preserve_thinking => false,
            add_vision_id => false,
            tools => tools,
        })
        .map_err(|error| {
            RuntimeError::new(format!("failed to render Qwen chat template: {error}")).into()
        })
}

fn raise_template_exception(message: String) -> std::result::Result<String, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

fn normalize_qwen_template_for_minijinja(template: &str) -> String {
    template
        .replace("content.startswith(", "content|qwen_startswith(")
        .replace("content.endswith(", "content|qwen_endswith(")
        .replace(
            "content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n')",
            "content|qwen_reasoning_content",
        )
        .replace(
            "content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')",
            "content|qwen_reasoning_content",
        )
        .replace(
            "content.split('</think>')[-1].lstrip('\\n')",
            "content|qwen_content_after_think",
        )
        .replace(
            "content.split('</think>')[-1].lstrip('\n')",
            "content|qwen_content_after_think",
        )
}

fn qwen_startswith(value: &str, prefix: &str) -> bool {
    value.starts_with(prefix)
}

fn qwen_endswith(value: &str, suffix: &str) -> bool {
    value.ends_with(suffix)
}

fn qwen_reasoning_content(value: &str) -> String {
    let before_think_end = value.split("</think>").next().unwrap_or_default();
    let before_think_end = before_think_end.trim_end_matches('\n');
    before_think_end
        .rsplit("<think>")
        .next()
        .unwrap_or_default()
        .trim_start_matches('\n')
        .to_string()
}

fn qwen_content_after_think(value: &str) -> String {
    value
        .rsplit("</think>")
        .next()
        .unwrap_or_default()
        .trim_start_matches('\n')
        .to_string()
}

fn render_chatml_fallback(
    messages: &[QwenChatMessage],
    options: QwenChatTemplateOptions,
) -> Result<String> {
    let mut output = String::new();
    for message in messages {
        output.push_str("<|im_start|>");
        output.push_str(message.role.as_str());
        output.push('\n');
        output.push_str(message.content());
        output.push_str("<|im_end|>\n");
    }
    if options.add_generation_prompt {
        output.push_str("<|im_start|>assistant\n");
        if options.enable_thinking {
            output.push_str("<think>\n");
        } else {
            output.push_str("<think>\n\n</think>\n\n");
        }
    }
    Ok(output)
}
