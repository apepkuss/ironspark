use std::fs;
use std::path::{Path, PathBuf};

use ironspark_qwen::chat::{QwenChatMessage, QwenChatTemplate, QwenChatTemplateOptions};
use ironspark_qwen::tokenizer::QwenTokenizer;

#[test]
fn qwen_chat_template_fallback_renders_chatml_prompt_without_thinking() {
    let template = QwenChatTemplate::from_tokenizer_config_json(r#"{"chat_template":null}"#)
        .expect("parse tokenizer config");
    let messages = [
        QwenChatMessage::system("You are concise."),
        QwenChatMessage::user("Hello"),
    ];

    let prompt = template
        .render(
            &messages,
            QwenChatTemplateOptions::new()
                .with_add_generation_prompt(true)
                .with_enable_thinking(false),
        )
        .expect("render chat template");

    assert_eq!(
        prompt,
        concat!(
            "<|im_start|>system\nYou are concise.<|im_end|>\n",
            "<|im_start|>user\nHello<|im_end|>\n",
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
    );
}

#[test]
fn qwen_chat_template_renders_configured_jinja_template() {
    let template = QwenChatTemplate::from_tokenizer_config_json(
        r#"{"chat_template":"{%- for message in messages -%}{{ message.role }}={{ message.content }};{%- endfor -%}{%- if add_generation_prompt -%}assistant=<go>{%- endif -%}"}"#,
    )
    .expect("parse tokenizer config");
    let messages = [
        QwenChatMessage::system("Rules"),
        QwenChatMessage::user("Ping"),
    ];

    let prompt = template
        .render(
            &messages,
            QwenChatTemplateOptions::new().with_add_generation_prompt(true),
        )
        .expect("render configured template");

    assert_eq!(prompt, "system=Rules;user=Ping;assistant=<go>");
}

#[test]
fn qwen_chat_template_supports_qwen_string_method_syntax() {
    let template = QwenChatTemplate::from_tokenizer_config_json(
        r#"{"chat_template":"{%- set content = messages[0].content -%}{%- if content.startswith('<tool_response>') and content.endswith('</tool_response>') -%}tool{%- else -%}plain{%- endif -%}"}"#,
    )
    .expect("parse tokenizer config");
    let messages = [QwenChatMessage::user("<tool_response>ok</tool_response>")];

    let prompt = template
        .render(&messages, QwenChatTemplateOptions::new())
        .expect("render configured template with string methods");

    assert_eq!(prompt, "tool");
}

#[test]
fn qwen_chat_template_supports_qwen_thinking_split_syntax() {
    let template = QwenChatTemplate::from_tokenizer_config_json(
        r#"{"chat_template":"{%- set content = messages[0].content -%}{%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') -%}{%- set content = content.split('</think>')[-1].lstrip('\n') -%}{{ reasoning_content }}|{{ content }}"}"#,
    )
    .expect("parse tokenizer config");
    let messages = [QwenChatMessage::assistant("<think>\nwhy\n</think>\nanswer")];

    let prompt = template
        .render(&messages, QwenChatTemplateOptions::new())
        .expect("render configured template with thinking split methods");

    assert_eq!(prompt, "why|answer");
}

#[test]
fn qwen_chat_template_rejects_system_message_after_first_position() {
    let template = QwenChatTemplate::from_tokenizer_config_json(r#"{"chat_template":null}"#)
        .expect("parse tokenizer config");
    let messages = [
        QwenChatMessage::user("Hello"),
        QwenChatMessage::system("Too late"),
    ];

    let error = template
        .render(&messages, QwenChatTemplateOptions::new())
        .expect_err("system after first should fail");

    assert!(
        error.to_string().contains("System message"),
        "unexpected error: {error}"
    );
}

#[test]
#[ignore = "requires local Qwen3.5-4B tokenizer under ~/.ironmlx/models"]
fn qwen35_tokenizer_encodes_decodes_text_and_resolves_eos_token_id() {
    let snapshot = qwen35_4b_snapshot_dir().expect("find local Qwen3.5-4B MLX snapshot");
    let tokenizer = QwenTokenizer::from_files(
        snapshot.join("tokenizer.json"),
        snapshot.join("tokenizer_config.json"),
    )
    .expect("load tokenizer");

    let token_ids = tokenizer.encode("Hello, ironspark").expect("encode text");
    assert!(!token_ids.is_empty());
    let decoded = tokenizer.decode(&token_ids).expect("decode text");
    assert!(
        decoded.contains("Hello") && decoded.contains("ironspark"),
        "unexpected decoded text: {decoded}"
    );
    assert!(tokenizer.eos_token_id().is_some());
}

#[test]
#[ignore = "requires local Qwen3.5-4B tokenizer under ~/.ironmlx/models"]
fn qwen35_tokenizer_apply_chat_template_falls_back_to_chatml_and_encodes() {
    let snapshot = qwen35_4b_snapshot_dir().expect("find local Qwen3.5-4B MLX snapshot");
    let tokenizer = QwenTokenizer::from_files(
        snapshot.join("tokenizer.json"),
        snapshot.join("tokenizer_config.json"),
    )
    .expect("load tokenizer");
    let messages = [QwenChatMessage::user("Hello")];

    let prompt = tokenizer
        .apply_chat_template(
            &messages,
            QwenChatTemplateOptions::new()
                .with_add_generation_prompt(true)
                .with_enable_thinking(false),
        )
        .expect("apply chat template");
    let token_ids = tokenizer
        .encode_chat(
            &messages,
            QwenChatTemplateOptions::new()
                .with_add_generation_prompt(true)
                .with_enable_thinking(false),
        )
        .expect("encode chat prompt");

    assert_eq!(
        prompt,
        concat!(
            "<|im_start|>user\nHello<|im_end|>\n",
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
    );
    assert!(!token_ids.is_empty());
}

#[test]
#[ignore = "requires local Qwen3.6 MTP tokenizer under ~/.ironmlx/models"]
fn qwen36_mtp_chat_template_renders_local_configured_template() {
    let snapshot = qwen36_27b_mtp_snapshot_dir().expect("find local Qwen3.6 MTP snapshot");
    let template =
        QwenChatTemplate::from_tokenizer_config_file(snapshot.join("tokenizer_config.json"))
            .expect("load chat template");
    let messages = [
        QwenChatMessage::system("You are concise."),
        QwenChatMessage::user("Hello"),
    ];

    let prompt = template
        .render(
            &messages,
            QwenChatTemplateOptions::new()
                .with_add_generation_prompt(true)
                .with_enable_thinking(false),
        )
        .expect("render local configured template");

    assert!(prompt.contains("<|im_start|>system\nYou are concise.<|im_end|>"));
    assert!(prompt.contains("<|im_start|>user\nHello<|im_end|>"));
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

fn qwen35_4b_snapshot_dir() -> Option<PathBuf> {
    let root = std::env::var_os("IRONSPARK_QWEN35_4B_MLX_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME is set"))
                .join(".ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit")
        });
    if root.join("tokenizer.json").is_file() && root.join("tokenizer_config.json").is_file() {
        return Some(root);
    }
    let snapshots = root.join("snapshots");
    let mut candidates = fs::read_dir(snapshots)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| is_qwen35_4b_snapshot(path))
        .collect::<Vec<_>>();
    candidates.sort();
    candidates.into_iter().next()
}

fn is_qwen35_4b_snapshot(path: &Path) -> bool {
    path.join("tokenizer.json").is_file() && path.join("tokenizer_config.json").is_file()
}

fn qwen36_27b_mtp_snapshot_dir() -> Option<PathBuf> {
    let root = std::env::var_os("IRONSPARK_QWEN36_27B_MTP_MLX_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME is set"))
                .join(".ironmlx/models/models--mlx-community--Qwen3.6-27B-MTP-4bit")
        });
    if root.join("tokenizer.json").is_file() && root.join("tokenizer_config.json").is_file() {
        return Some(root);
    }
    let snapshots = root.join("snapshots");
    let mut candidates = fs::read_dir(snapshots)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| is_qwen35_4b_snapshot(path))
        .collect::<Vec<_>>();
    candidates.sort();
    candidates.into_iter().next()
}
