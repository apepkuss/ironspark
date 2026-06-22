use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::generator::{GenerateOptions, QwenGenerator};
use ironspark_qwen::loader::SafeTensorsShardSet;
use ironspark_qwen::model::load_qwen_mlx_model_weights_from_shards;
use ironspark_qwen::tokenizer::QwenTokenizer;
use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

#[derive(Clone, Debug, Eq, PartialEq)]
struct QwenGenerateOptions {
    model_dir: Option<PathBuf>,
    prompt_token_ids: Option<Vec<u32>>,
    prompt_text: Option<String>,
    max_new_tokens: usize,
    max_seq_len: Option<usize>,
    eos_token_id: Option<u32>,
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
            max_new_tokens: 16,
            max_seq_len: None,
            eos_token_id: None,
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
        "usage: qwen_generate (--prompt 1,2,3 | --text TEXT) [--model-dir PATH] [--max-new-tokens N] [--max-seq-len N] [--eos-token-id ID]"
    }

    fn validate(&self) -> Result<()> {
        if self.prompt_token_ids.is_some() == self.prompt_text.is_some() {
            return Err(RuntimeError::new(
                "qwen_generate requires exactly one of --prompt or --text",
            )
            .into());
        }
        if let Some(text) = &self.prompt_text {
            if text.is_empty() {
                return Err(RuntimeError::new("qwen_generate --text must not be empty").into());
            }
        }
        if self.max_new_tokens == 0 {
            return Err(RuntimeError::new("qwen_generate max-new-tokens must be > 0").into());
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
}

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", QwenGenerateOptions::usage());
        return Ok(());
    }
    let options = QwenGenerateOptions::parse(args)?;
    let snapshot = find_snapshot_dir(options.model_dir.as_deref())?;
    let tokenizer = if options.prompt_text.is_some() {
        Some(QwenTokenizer::from_files(
            snapshot.join("tokenizer.json"),
            snapshot.join("tokenizer_config.json"),
        )?)
    } else {
        None
    };
    let prompt_token_ids = match (&options.prompt_token_ids, &options.prompt_text, &tokenizer) {
        (Some(token_ids), None, _) => token_ids.clone(),
        (None, Some(text), Some(tokenizer)) => tokenizer.encode(text)?,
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
    let generate_started = Instant::now();
    let output = generator.generate_token_ids(&prompt_token_ids, generate_options)?;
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
