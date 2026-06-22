use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::generation::{qwen_mlx_prefill_logits_metal_fused, QwenMlxMetalSession};
use ironspark_qwen::loader::{
    load_mlx_dense_tensor_by_name_from_shards, load_mlx_q4_affine_tensor_by_name_from_shards,
    load_qwen_mlx_full_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_full_attention_layer_q4_from_shards,
    load_qwen_mlx_linear_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_linear_attention_layer_q4_from_shards, SafeTensorDType, SafeTensorsShardSet,
};
use ironspark_qwen::model::{
    QwenMlxFullAttentionLayerWeights, QwenMlxLayerWeights, QwenMlxLinearAttentionLayerWeights,
    QwenMlxModelWeights,
};
use ironspark_qwen::session_bench::SessionBenchOptions;
use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::bench::{run_benchmark, BenchCase, BenchResult, WorkloadEstimate};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", SessionBenchOptions::usage());
        return Ok(());
    }
    let options = SessionBenchOptions::parse(args)?;
    let snapshot = find_snapshot_dir(&options)?;
    let config_json = fs::read_to_string(snapshot.join("config.json")).map_err(|error| {
        RuntimeError::new(format!(
            "failed to read config from {}: {error}",
            snapshot.display()
        ))
    })?;
    let config = QwenMlxConfig::from_json_str(&config_json)?;
    let shards =
        SafeTensorsShardSet::from_index_file(snapshot.join("model.safetensors.index.json"))?;
    let model = load_partial_model(&shards, config, &options)?;
    let runtime = MetalRuntime::new()?;
    let prefix = token_ids(options.seq_len(), 1);
    let decode_tokens = token_ids(options.decode_len(), 101);

    println!(
        "session_bench model={} {} warmup={} iters={}",
        snapshot.display(),
        options.shape(),
        options.warmup_iters(),
        options.measure_iters()
    );

    println!(
        "{}",
        bench_stateless_prefill(&runtime, &model, &prefix, &options)?.to_line()
    );
    println!(
        "{}",
        bench_session_batched_prefill(&runtime, &model, &prefix, &options)?.to_line()
    );
    println!(
        "{}",
        bench_session_decode(&runtime, &model, &prefix, decode_tokens[0], &options)?.to_line()
    );
    println!(
        "{}",
        bench_session_prefill_decode(&runtime, &model, &prefix, &decode_tokens, &options)?
            .to_line()
    );

    Ok(())
}

fn bench_stateless_prefill(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    options: &SessionBenchOptions,
) -> Result<BenchResult> {
    run_benchmark(
        BenchCase::new("qwen_session", "stateless_prefill", options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            let output = qwen_mlx_prefill_logits_metal_fused(runtime, prefix, model)?;
            std::hint::black_box(output);
            Ok(())
        },
    )
}

fn bench_session_batched_prefill(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    options: &SessionBenchOptions,
) -> Result<BenchResult> {
    let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
    run_benchmark(
        BenchCase::new("qwen_session", "session_batched_prefill", options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            let output = session.prefill_logits_batched(prefix)?;
            std::hint::black_box(output);
            Ok(())
        },
    )
}

fn bench_session_decode(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    decode_token: u32,
    options: &SessionBenchOptions,
) -> Result<BenchResult> {
    let mut samples = Vec::with_capacity(options.measure_iters());
    for _ in 0..options.warmup_iters() {
        let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
        session.prefill_logits_batched(prefix)?;
        let output = session.decode_logits(decode_token)?;
        std::hint::black_box(output);
    }
    for _ in 0..options.measure_iters() {
        let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
        session.prefill_logits_batched(prefix)?;
        let started = Instant::now();
        let output = session.decode_logits(decode_token)?;
        samples.push(started.elapsed());
        std::hint::black_box(output);
    }
    BenchResult::from_samples(
        BenchCase::new("qwen_session", "session_decode", options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        &samples,
    )
}

fn bench_session_prefill_decode(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    decode_tokens: &[u32],
    options: &SessionBenchOptions,
) -> Result<BenchResult> {
    let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
    run_benchmark(
        BenchCase::new("qwen_session", "session_prefill_decode", options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            let prefill = session.prefill_logits_batched(prefix)?;
            std::hint::black_box(prefill);
            for token in decode_tokens {
                let output = session.decode_logits(*token)?;
                std::hint::black_box(output);
            }
            Ok(())
        },
    )
}

fn load_partial_model(
    shards: &SafeTensorsShardSet,
    mut config: QwenMlxConfig,
    options: &SessionBenchOptions,
) -> Result<QwenMlxModelWeights> {
    let group_size = config.quantization.group_size;
    let bits = config.quantization.bits;
    config.text_config.num_hidden_layers = 2;
    config.text_config.layer_types =
        vec!["linear_attention".to_string(), "full_attention".to_string()];

    Ok(QwenMlxModelWeights {
        embed_tokens: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            "language_model.model.embed_tokens",
            group_size,
            bits,
        )?,
        layers: vec![
            QwenMlxLayerWeights::LinearAttention(Box::new(QwenMlxLinearAttentionLayerWeights {
                q4: load_qwen_mlx_linear_attention_layer_q4_from_shards(
                    shards,
                    options.linear_layer(),
                    group_size,
                    bits,
                )?,
                dense: load_qwen_mlx_linear_attention_layer_dense_weights_from_shards(
                    shards,
                    options.linear_layer(),
                )?,
            })),
            QwenMlxLayerWeights::FullAttention(Box::new(QwenMlxFullAttentionLayerWeights {
                q4: load_qwen_mlx_full_attention_layer_q4_from_shards(
                    shards,
                    options.full_layer(),
                    group_size,
                    bits,
                )?,
                dense: load_qwen_mlx_full_attention_layer_dense_weights_from_shards(
                    shards,
                    options.full_layer(),
                )?,
            })),
        ],
        norm_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            "language_model.model.norm.weight",
            SafeTensorDType::BF16,
        )?,
        config,
    })
}

fn find_snapshot_dir(options: &SessionBenchOptions) -> Result<PathBuf> {
    let root = options
        .model_dir()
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
            "no snapshot with config.json and model.safetensors.index.json under {}",
            root.display()
        ))
        .into()
    })
}

fn default_qwen35_root() -> PathBuf {
    PathBuf::from(env::var_os("HOME").expect("HOME must be set"))
        .join(".ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit")
}

fn is_snapshot_dir(path: &Path) -> bool {
    path.join("config.json").is_file() && path.join("model.safetensors.index.json").is_file()
}

fn token_ids(count: usize, offset: u32) -> Vec<u32> {
    (0..count).map(|index| offset + index as u32).collect()
}
