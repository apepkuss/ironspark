use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use ironspark_qwen::chat::{QwenChatMessage, QwenChatTemplateOptions};
use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::generator::{GenerateOptions, QwenGenerator, SamplingOptions};
use ironspark_qwen::loader::SafeTensorsShardSet;
use ironspark_qwen::model::load_qwen_mlx_model_weights_from_shards;
use ironspark_qwen::tokenizer::QwenTokenizer;
use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

#[derive(Clone, Debug, PartialEq)]
struct QwenGenerateOptions {
    model_dir: Option<PathBuf>,
    prompt_token_ids: Option<Vec<u32>>,
    prompt_text: Option<String>,
    system_prompt: Option<String>,
    user_message: Option<String>,
    assistant_prefix: Option<String>,
    enable_thinking: bool,
    max_new_tokens: usize,
    max_seq_len: Option<usize>,
    eos_token_id: Option<u32>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    seed: Option<u64>,
    stream: bool,
}

impl QwenGenerateOptions {
    fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<std::ffi::OsStr>,
    {
        let mut options = Self {
            model_dir: None,
            prompt_token_ids: None,
            prompt_text: None,
            system_prompt: None,
            user_message: None,
            assistant_prefix: None,
            enable_thinking: true,
            max_new_tokens: 16,
            max_seq_len: None,
            eos_token_id: None,
            temperature: None,
            top_k: None,
            top_p: None,
            seed: None,
            stream: false,
        };
        let mut args = args.into_iter();
        let _program = args.next();
        while let Some(arg) = args.next() {
            let arg = arg.as_ref().to_string_lossy();
            match arg.as_ref() {
                "--model-dir" => {
                    options.model_dir = Some(PathBuf::from(next_value(&mut args, "--model-dir")?));
                }
                "--prompt" => {
                    options.prompt_token_ids =
                        Some(parse_token_ids(&next_value(&mut args, "--prompt")?)?);
                }
                "--text" => {
                    options.prompt_text = Some(next_value(&mut args, "--text")?);
                }
                "--system" => {
                    options.system_prompt = Some(next_value(&mut args, "--system")?);
                }
                "--user" => {
                    options.user_message = Some(next_value(&mut args, "--user")?);
                }
                "--assistant-prefix" => {
                    options.assistant_prefix = Some(next_value(&mut args, "--assistant-prefix")?);
                }
                "--no-thinking" => {
                    options.enable_thinking = false;
                }
                "--max-new-tokens" => {
                    options.max_new_tokens =
                        parse_usize(next_value(&mut args, "--max-new-tokens")?, "max-new-tokens")?;
                }
                "--max-seq-len" => {
                    options.max_seq_len = Some(parse_usize(
                        next_value(&mut args, "--max-seq-len")?,
                        "max-seq-len",
                    )?);
                }
                "--eos-token-id" => {
                    options.eos_token_id = Some(parse_u32(
                        next_value(&mut args, "--eos-token-id")?,
                        "eos-token-id",
                    )?);
                }
                "--temperature" => {
                    options.temperature = Some(parse_f32(
                        next_value(&mut args, "--temperature")?,
                        "temperature",
                    )?);
                }
                "--top-k" => {
                    options.top_k = Some(parse_usize(next_value(&mut args, "--top-k")?, "top-k")?);
                }
                "--top-p" => {
                    options.top_p = Some(parse_f32(next_value(&mut args, "--top-p")?, "top-p")?);
                }
                "--seed" => {
                    options.seed = Some(parse_u64(next_value(&mut args, "--seed")?, "seed")?);
                }
                "--stream" => {
                    options.stream = true;
                }
                "--help" | "-h" => return Err(RuntimeError::new(Self::usage()).into()),
                _ => {
                    return Err(
                        RuntimeError::new(format!("unknown qwen_generate argument {arg}")).into(),
                    );
                }
            }
        }
        options.validate()?;
        Ok(options)
    }

    fn usage() -> &'static str {
        "usage: qwen_generate (--prompt 1,2,3 | --text TEXT | --user TEXT) [--system TEXT] [--assistant-prefix TEXT] [--no-thinking] [--model-dir PATH] [--max-new-tokens N] [--max-seq-len N] [--eos-token-id ID] [--temperature F] [--top-k N] [--top-p F] [--seed N] [--stream]"
    }

    fn validate(&self) -> Result<()> {
        let prompt_mode_count = usize::from(self.prompt_token_ids.is_some())
            + usize::from(self.prompt_text.is_some())
            + usize::from(self.user_message.is_some());
        if prompt_mode_count != 1 {
            return Err(RuntimeError::new(
                "qwen_generate requires exactly one of --prompt, --text, or --user",
            )
            .into());
        }
        if let Some(text) = &self.prompt_text {
            if text.is_empty() {
                return Err(RuntimeError::new("qwen_generate --text must not be empty").into());
            }
        }
        if let Some(user_message) = &self.user_message {
            if user_message.is_empty() {
                return Err(RuntimeError::new("qwen_generate --user must not be empty").into());
            }
        }
        if self.user_message.is_none()
            && (self.system_prompt.is_some()
                || self.assistant_prefix.is_some()
                || !self.enable_thinking)
        {
            return Err(RuntimeError::new(
                "qwen_generate --system, --assistant-prefix, and --no-thinking require --user",
            )
            .into());
        }
        if self.max_new_tokens == 0 {
            return Err(RuntimeError::new("qwen_generate max-new-tokens must be > 0").into());
        }
        if let Some(temperature) = self.temperature {
            if !temperature.is_finite() || temperature <= 0.0 {
                return Err(RuntimeError::new(format!(
                    "qwen_generate temperature must be finite and > 0, got {temperature}"
                ))
                .into());
            }
        }
        if self.top_k == Some(0) {
            return Err(RuntimeError::new("qwen_generate top-k must be > 0").into());
        }
        if let Some(top_p) = self.top_p {
            if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
                return Err(RuntimeError::new(format!(
                    "qwen_generate top-p must be finite and in (0, 1], got {top_p}"
                ))
                .into());
            }
        }
        Ok(())
    }

    fn resolved_max_seq_len(&self, prompt_token_ids: &[u32]) -> Result<usize> {
        let requested_len = prompt_token_ids
            .len()
            .checked_add(self.max_new_tokens)
            .ok_or_else(|| RuntimeError::new("qwen_generate requested length overflow"))?;
        if let Some(max_seq_len) = self.max_seq_len {
            if requested_len > max_seq_len {
                return Err(RuntimeError::new(format!(
                    "qwen_generate prompt_len {} + max_new_tokens {} exceeds max_seq_len {max_seq_len}",
                    prompt_token_ids.len(),
                    self.max_new_tokens
                ))
                .into());
            }
        }
        match self.max_seq_len {
            Some(max_seq_len) => Ok(max_seq_len),
            None => Ok(requested_len),
        }
    }

    fn sampling_options(&self) -> Option<SamplingOptions> {
        let sampling_requested = self.temperature.is_some()
            || self.top_k.is_some()
            || self.top_p.is_some()
            || self.seed.is_some();
        if !sampling_requested {
            return None;
        }

        let mut sampling = SamplingOptions::new(self.seed.unwrap_or(0));
        if let Some(temperature) = self.temperature {
            sampling = sampling.with_temperature(temperature);
        }
        if let Some(top_k) = self.top_k {
            sampling = sampling.with_top_k(top_k);
        }
        if let Some(top_p) = self.top_p {
            sampling = sampling.with_top_p(top_p);
        }
        Some(sampling)
    }
}

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", QwenGenerateOptions::usage());
        return Ok(());
    }
    let options = QwenGenerateOptions::parse(args)?;
    let snapshot = find_snapshot_dir(options.model_dir.as_deref())?;
    let tokenizer = if options.prompt_text.is_some() || options.user_message.is_some() {
        Some(QwenTokenizer::from_files(
            snapshot.join("tokenizer.json"),
            snapshot.join("tokenizer_config.json"),
        )?)
    } else {
        None
    };
    let prompt_token_ids = match (
        &options.prompt_token_ids,
        &options.prompt_text,
        &options.user_message,
        &tokenizer,
    ) {
        (Some(token_ids), None, None, _) => token_ids.clone(),
        (None, Some(text), None, Some(tokenizer)) => tokenizer.encode(text)?,
        (None, None, Some(_), Some(tokenizer)) => encode_chat_prompt(&options, tokenizer)?,
        _ => {
            return Err(RuntimeError::new("qwen_generate prompt mode mismatch").into());
        }
    };
    let max_seq_len = options.resolved_max_seq_len(&prompt_token_ids)?;

    let load_started = Instant::now();
    let config_json = fs::read_to_string(snapshot.join("config.json")).map_err(|error| {
        RuntimeError::new(format!(
            "failed to read config from {}: {error}",
            snapshot.display()
        ))
    })?;
    let config = QwenMlxConfig::from_json_str(&config_json)?;
    let shards =
        SafeTensorsShardSet::from_index_file(snapshot.join("model.safetensors.index.json"))?;
    let model = load_qwen_mlx_model_weights_from_shards(&shards, config)?;
    let runtime = MetalRuntime::new()?;
    let mut generator = QwenGenerator::new(&runtime, &model, max_seq_len)?;
    let load_elapsed = load_started.elapsed();

    let mut generate_options = GenerateOptions::new(options.max_new_tokens);
    if let Some(eos_token_id) = options
        .eos_token_id
        .or_else(|| tokenizer.as_ref().and_then(QwenTokenizer::eos_token_id))
    {
        generate_options = generate_options.with_eos_token_id(eos_token_id);
    }
    if let Some(sampling) = options.sampling_options() {
        generate_options = generate_options.with_sampling(sampling);
    }
    let generate_started = Instant::now();
    let output = generate_with_optional_streaming(
        &mut generator,
        &prompt_token_ids,
        generate_options,
        tokenizer.as_ref(),
        options.stream,
    )?;
    let generate_elapsed = generate_started.elapsed();

    println!(
        "qwen_generate model={} prompt_len={} max_new_tokens={} max_seq_len={} load_ms={:.3} generate_ms={:.3}",
        snapshot.display(),
        output.prompt_len(),
        generate_options.max_new_tokens(),
        max_seq_len,
        load_elapsed.as_secs_f64() * 1000.0,
        generate_elapsed.as_secs_f64() * 1000.0
    );
    println!("generated_token_ids={:?}", output.generated_token_ids());
    if let Some(tokenizer) = &tokenizer {
        println!(
            "generated_text={}",
            tokenizer.decode(output.generated_token_ids())?
        );
    }
    println!(
        "finish_reason={:?} decoded_len={}",
        output.finish_reason(),
        output.decoded_len()
    );
    Ok(())
}

fn encode_chat_prompt(
    options: &QwenGenerateOptions,
    tokenizer: &QwenTokenizer,
) -> Result<Vec<u32>> {
    let mut messages = Vec::new();
    if let Some(system_prompt) = &options.system_prompt {
        messages.push(QwenChatMessage::system(system_prompt));
    }
    let user_message = options
        .user_message
        .as_ref()
        .ok_or_else(|| RuntimeError::new("qwen_generate chat mode requires --user"))?;
    messages.push(QwenChatMessage::user(user_message));

    let mut prompt = tokenizer.apply_chat_template(
        &messages,
        QwenChatTemplateOptions::new()
            .with_add_generation_prompt(true)
            .with_enable_thinking(options.enable_thinking),
    )?;
    if let Some(assistant_prefix) = &options.assistant_prefix {
        prompt.push_str(assistant_prefix);
    }
    tokenizer.encode(&prompt)
}

fn generate_with_optional_streaming(
    generator: &mut QwenGenerator<'_, '_>,
    prompt_token_ids: &[u32],
    generate_options: GenerateOptions,
    tokenizer: Option<&QwenTokenizer>,
    stream: bool,
) -> Result<ironspark_qwen::generator::GenerateOutput> {
    if !stream {
        return generator.generate_token_ids(prompt_token_ids, generate_options);
    }

    match tokenizer {
        Some(tokenizer) => {
            let mut streamed_token_ids = Vec::with_capacity(generate_options.max_new_tokens());
            let mut streamed_text = String::new();
            print!("streamed_text=");
            flush_stdout()?;
            let output = generator.generate_token_ids_streaming(
                prompt_token_ids,
                generate_options,
                |token| {
                    streamed_token_ids.push(token.token_id());
                    let next_text = tokenizer.decode(&streamed_token_ids)?;
                    if let Some(delta) = next_text.strip_prefix(&streamed_text) {
                        print!("{delta}");
                    } else {
                        print!("{next_text}");
                    }
                    flush_stdout()?;
                    streamed_text = next_text;
                    Ok(())
                },
            )?;
            println!();
            Ok(output)
        }
        None => {
            generator.generate_token_ids_streaming(prompt_token_ids, generate_options, |token| {
                println!("streamed_token_id={}", token.token_id());
                Ok(())
            })
        }
    }
}

fn parse_token_ids(value: &str) -> Result<Vec<u32>> {
    let mut token_ids = Vec::new();
    for item in value.split([',', ' ']) {
        if item.is_empty() {
            continue;
        }
        token_ids.push(parse_u32(item.to_owned(), "prompt token id")?);
    }
    if token_ids.is_empty() {
        return Err(RuntimeError::new("prompt token list must not be empty").into());
    }
    Ok(token_ids)
}

fn parse_usize(value: String, name: &str) -> Result<usize> {
    value
        .parse::<usize>()
        .map_err(|error| RuntimeError::new(format!("{name} must be a usize: {error}")).into())
}

fn parse_u32(value: String, name: &str) -> Result<u32> {
    value
        .parse::<u32>()
        .map_err(|error| RuntimeError::new(format!("{name} must be a u32: {error}")).into())
}

fn parse_u64(value: String, name: &str) -> Result<u64> {
    value
        .parse::<u64>()
        .map_err(|error| RuntimeError::new(format!("{name} must be a u64: {error}")).into())
}

fn parse_f32(value: String, name: &str) -> Result<f32> {
    value
        .parse::<f32>()
        .map_err(|error| RuntimeError::new(format!("{name} must be an f32: {error}")).into())
}

fn flush_stdout() -> Result<()> {
    io::stdout()
        .flush()
        .map_err(|error| RuntimeError::new(format!("failed to flush stdout: {error}")).into())
}

fn next_value<I, S>(args: &mut I, name: &str) -> Result<String>
where
    I: Iterator<Item = S>,
    S: AsRef<std::ffi::OsStr>,
{
    args.next()
        .map(|value| value.as_ref().to_string_lossy().into_owned())
        .ok_or_else(|| RuntimeError::new(format!("{name} requires a value")).into())
}

fn find_snapshot_dir(model_dir: Option<&Path>) -> Result<PathBuf> {
    let root = model_dir
        .map(Path::to_path_buf)
        .or_else(|| env::var_os("IRONSPARK_QWEN35_4B_MLX_DIR").map(PathBuf::from))
        .unwrap_or_else(default_qwen35_root);
    if is_snapshot_dir(&root) {
        return Ok(root);
    }
    let snapshots = root.join("snapshots");
    let mut candidates = fs::read_dir(&snapshots)
        .map_err(|error| {
            RuntimeError::new(format!(
                "failed to read snapshots directory {}: {error}",
                snapshots.display()
            ))
        })?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| is_snapshot_dir(path))
        .collect::<Vec<_>>();
    candidates.sort();
    candidates.into_iter().next().ok_or_else(|| {
        RuntimeError::new(format!(
            "no snapshot with config.json and model.safetensors.index.json found under {}",
            root.display()
        ))
        .into()
    })
}

fn is_snapshot_dir(path: &Path) -> bool {
    path.join("config.json").is_file() && path.join("model.safetensors.index.json").is_file()
}

fn default_qwen35_root() -> PathBuf {
    PathBuf::from(env::var_os("HOME").expect("HOME is set"))
        .join(".ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_generate_options_parse_sampling_and_streaming_flags() {
        let options = QwenGenerateOptions::parse([
            "qwen_generate",
            "--text",
            "Hello",
            "--max-new-tokens",
            "3",
            "--temperature",
            "0.8",
            "--top-k",
            "32",
            "--top-p",
            "0.95",
            "--seed",
            "42",
            "--stream",
        ])
        .expect("parse options");

        assert_eq!(options.prompt_text.as_deref(), Some("Hello"));
        assert_eq!(options.max_new_tokens, 3);
        assert_eq!(options.temperature, Some(0.8));
        assert_eq!(options.top_k, Some(32));
        assert_eq!(options.top_p, Some(0.95));
        assert_eq!(options.seed, Some(42));
        assert!(options.stream);
    }

    #[test]
    fn qwen_generate_options_reject_invalid_top_p() {
        let error =
            QwenGenerateOptions::parse(["qwen_generate", "--prompt", "1,2", "--top-p", "0"])
                .expect_err("invalid top-p should fail");

        assert!(
            error.to_string().contains("top-p"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn qwen_generate_options_parse_chat_flags() {
        let options = QwenGenerateOptions::parse([
            "qwen_generate",
            "--system",
            "You are concise.",
            "--user",
            "Hello",
            "--assistant-prefix",
            "Answer:",
            "--no-thinking",
        ])
        .expect("parse chat options");

        assert_eq!(options.system_prompt.as_deref(), Some("You are concise."));
        assert_eq!(options.user_message.as_deref(), Some("Hello"));
        assert_eq!(options.assistant_prefix.as_deref(), Some("Answer:"));
        assert!(!options.enable_thinking);
    }

    #[test]
    fn qwen_generate_options_reject_chat_modifiers_without_user_message() {
        let error = QwenGenerateOptions::parse([
            "qwen_generate",
            "--text",
            "Hello",
            "--system",
            "You are concise.",
        ])
        .expect_err("system without chat user should fail");

        assert!(
            error.to_string().contains("--user"),
            "unexpected error: {error}"
        );
    }
}
