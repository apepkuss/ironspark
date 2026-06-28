use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::generation::QwenMlxMetalSession;
use ironspark_qwen::loader::SafeTensorsShardSet;
use ironspark_qwen::model::load_qwen_mlx_model_weights_from_shards;
use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", usage());
        return Ok(());
    }
    let options = Options::parse(args)?;
    let snapshot = resolve_model_snapshot_dir(&options.model_dir)?;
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
    let token_ids = token_ids(options.seq_len, model.config.text_config.vocab_size);
    let mut totals = BTreeMap::<&'static str, Duration>::new();
    let mut last_layer_index = 0_usize;

    for _ in 0..options.warmup {
        let mut session = QwenMlxMetalSession::new(&runtime, &model, options.max_seq_len)?;
        let _ = session.profile_initial_linear_attention_prefill(&token_ids)?;
    }

    for _ in 0..options.iters {
        let mut session = QwenMlxMetalSession::new(&runtime, &model, options.max_seq_len)?;
        let profile = session.profile_initial_linear_attention_prefill(&token_ids)?;
        last_layer_index = profile.layer_index;
        for step in profile.steps {
            *totals.entry(step.name).or_default() += step.elapsed;
        }
    }

    let mut total = Duration::ZERO;
    for elapsed in totals.values() {
        total += *elapsed;
    }
    println!(
        "op=checkpoint_linear_attention_profile layer_index={} seq_len={} warmup={} iters={} total_mean_us={:.3}",
        last_layer_index,
        options.seq_len,
        options.warmup,
        options.iters,
        duration_mean_us(total, options.iters),
    );
    for (name, elapsed) in totals {
        println!(
            "op=checkpoint_linear_attention_profile layer_index={} seq_len={} step={} mean_us={:.3} share={:.4}",
            last_layer_index,
            options.seq_len,
            name,
            duration_mean_us(elapsed, options.iters),
            elapsed.as_secs_f64() / total.as_secs_f64(),
        );
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct Options {
    model_dir: PathBuf,
    seq_len: usize,
    max_seq_len: usize,
    warmup: usize,
    iters: usize,
}

impl Options {
    fn parse(args: Vec<String>) -> Result<Self> {
        let mut model_dir = None;
        let mut seq_len = 32768_usize;
        let mut max_seq_len = 32769_usize;
        let mut warmup = 0_usize;
        let mut iters = 1_usize;
        let mut index = 1;
        while index < args.len() {
            match args[index].as_str() {
                "--model-dir" => {
                    index += 1;
                    model_dir = Some(PathBuf::from(required_arg(&args, index, "--model-dir")?));
                }
                "--seq-len" => {
                    index += 1;
                    seq_len = parse_usize(required_arg(&args, index, "--seq-len")?, "seq-len")?;
                }
                "--max-seq-len" => {
                    index += 1;
                    max_seq_len =
                        parse_usize(required_arg(&args, index, "--max-seq-len")?, "max-seq-len")?;
                }
                "--warmup" => {
                    index += 1;
                    warmup = parse_usize(required_arg(&args, index, "--warmup")?, "warmup")?;
                }
                "--iters" => {
                    index += 1;
                    iters = parse_usize(required_arg(&args, index, "--iters")?, "iters")?;
                }
                other => {
                    return Err(RuntimeError::new(format!(
                        "unknown checkpoint_linear_attention_profile argument {other}"
                    ))
                    .into());
                }
            }
            index += 1;
        }
        let model_dir = model_dir.ok_or_else(|| {
            RuntimeError::new("checkpoint_linear_attention_profile requires --model-dir")
        })?;
        validate_model_dir(&model_dir)?;
        if seq_len == 0 || max_seq_len < seq_len || iters == 0 {
            return Err(RuntimeError::new(
                "checkpoint_linear_attention_profile requires seq-len > 0, max-seq-len >= seq-len, and iters > 0",
            )
            .into());
        }
        Ok(Self {
            model_dir,
            seq_len,
            max_seq_len,
            warmup,
            iters,
        })
    }
}

fn usage() -> &'static str {
    "usage: checkpoint_linear_attention_profile --model-dir PATH [--seq-len N] [--max-seq-len N] [--warmup N] [--iters N]"
}

fn resolve_model_snapshot_dir(root: &Path) -> Result<PathBuf> {
    if root.join("config.json").is_file() {
        return Ok(root.to_path_buf());
    }
    let ref_path = root.join("refs/main");
    if ref_path.is_file() {
        let snapshot = fs::read_to_string(&ref_path)
            .map_err(|error| {
                RuntimeError::new(format!("failed to read {}: {error}", ref_path.display()))
            })?
            .trim()
            .to_string();
        let snapshot_dir = root.join("snapshots").join(snapshot);
        if snapshot_dir.join("config.json").is_file() {
            return Ok(snapshot_dir);
        }
    }
    Err(RuntimeError::new(format!(
        "checkpoint_linear_attention_profile could not resolve model snapshot under {}",
        root.display()
    ))
    .into())
}

fn validate_model_dir(path: &Path) -> Result<()> {
    resolve_model_snapshot_dir(path).map(|_| ())
}

fn required_arg<'a>(args: &'a [String], index: usize, name: &str) -> Result<&'a str> {
    args.get(index)
        .map(String::as_str)
        .ok_or_else(|| RuntimeError::new(format!("{name} requires a value")).into())
}

fn parse_usize(value: &str, name: &str) -> Result<usize> {
    value
        .parse::<usize>()
        .map_err(|error| RuntimeError::new(format!("invalid {name} value {value}: {error}")).into())
}

fn token_ids(seq_len: usize, vocab_size: usize) -> Vec<u32> {
    (0..seq_len)
        .map(|index| ((index % (vocab_size - 1)) + 1) as u32)
        .collect()
}

fn duration_mean_us(duration: Duration, iters: usize) -> f64 {
    duration.as_secs_f64() * 1_000_000.0 / iters as f64
}
