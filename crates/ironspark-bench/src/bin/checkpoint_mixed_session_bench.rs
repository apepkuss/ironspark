use std::env;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ironspark_bench::{
    checkpoint_mixed_session_bench_usage, BenchOutputFormat, CheckpointMixedSessionBenchOptions,
    MixedSessionBenchResultRecord, MixedSessionBenchShape, METAL_BACKEND_ID, QWEN_MIXED_SESSION_OP,
};
use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::generation::{
    qwen_mlx_embed_tokens_metal_fused, qwen_mlx_model_hidden_metal_fused,
    qwen_mlx_prefill_last_logits_metal_fused, qwen_mlx_prefill_logits_metal_fused,
    QwenMlxMetalSession, QwenMlxMetalSessionAllocationReport,
};
use ironspark_qwen::loader::SafeTensorsShardSet;
use ironspark_qwen::model::{
    load_qwen_mlx_model_weights_from_shards, QwenMlxLayerKind, QwenMlxModelWeights,
};
use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::bench::{run_benchmark, BenchCase, BenchResult, WorkloadEstimate};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", checkpoint_mixed_session_bench_usage());
        return Ok(());
    }

    let options = CheckpointMixedSessionBenchOptions::parse(args)?;
    let snapshot = resolve_model_snapshot_dir(options.model_dir())?;
    let config_json = fs::read_to_string(snapshot.join("config.json")).map_err(|error| {
        RuntimeError::new(format!(
            "failed to read config from {}: {error}",
            snapshot.display()
        ))
    })?;
    let config = QwenMlxConfig::from_json_str(&config_json)?;
    let shards =
        SafeTensorsShardSet::from_index_file(snapshot.join("model.safetensors.index.json"))?;
    let model = load_mixed_session_model(&shards, config, options.layer_count())?;
    let runtime = MetalRuntime::new()?;
    let prefix = token_ids(options.seq_len(), 1);
    let decode_tokens = token_ids(options.decode_len(), 101);
    let layer_plan = layer_plan(&model);

    for record in run_mixed_session_benchmarks(
        &runtime,
        &model,
        &layer_plan,
        &prefix,
        &decode_tokens,
        &options,
    )? {
        match options.output_format() {
            BenchOutputFormat::Line => println!("{}", record.to_line()),
            BenchOutputFormat::Json => println!("{}", record.to_json_line()?),
        }
    }
    Ok(())
}

fn run_mixed_session_benchmarks(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    layer_plan: &str,
    prefix: &[u32],
    decode_tokens: &[u32],
    options: &CheckpointMixedSessionBenchOptions,
) -> Result<Vec<MixedSessionBenchResultRecord>> {
    let mut records = Vec::with_capacity(options.modes().len());

    if options.includes_mode("stateless_prefill") {
        let result = bench_stateless_prefill(runtime, model, layer_plan, prefix, options)?;
        let output = run_stateless_prefill(runtime, model, prefix, options)?;
        records.push(record_from_result(
            layer_plan,
            options,
            result,
            checksum(&output),
            None,
            f32_readback_bytes(&output),
        ));
    }

    if options.includes_mode("session_batched_prefill") {
        let result = bench_session_batched_prefill(runtime, model, layer_plan, prefix, options)?;
        let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
        let output = run_session_prefill(&mut session, prefix, options)?;
        let allocation = session.allocation_report();
        records.push(record_from_result(
            layer_plan,
            options,
            result,
            checksum(&output),
            Some(allocation),
            f32_readback_bytes(&output),
        ));
    }

    if options.includes_mode("session_decode") {
        let result = bench_session_decode(
            runtime,
            model,
            layer_plan,
            prefix,
            decode_tokens[0],
            options,
        )?;
        let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
        run_session_prefill(&mut session, prefix, options)?;
        release_prefill_scratch_before_decode(&mut session, options);
        let output = run_session_decode(&mut session, decode_tokens[0], options)?;
        let allocation = session.allocation_report();
        records.push(record_from_result(
            layer_plan,
            options,
            result,
            checksum(&output),
            Some(allocation),
            f32_readback_bytes(&output),
        ));
    }

    if options.includes_mode("session_prefill_decode") {
        let result = bench_session_prefill_decode(
            runtime,
            model,
            layer_plan,
            prefix,
            decode_tokens,
            options,
        )?;
        let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
        let output =
            run_session_prefill_decode_on_session(&mut session, prefix, decode_tokens, options)?;
        let allocation = session.allocation_report();
        records.push(record_from_result(
            layer_plan,
            options,
            result,
            checksum(&output),
            Some(allocation),
            f32_readback_bytes(&output),
        ));
    }

    Ok(records)
}

fn record_from_result(
    layer_plan: &str,
    options: &CheckpointMixedSessionBenchOptions,
    result: BenchResult,
    checksum: (f64, f64),
    allocation: Option<QwenMlxMetalSessionAllocationReport>,
    output_readback_bytes: usize,
) -> MixedSessionBenchResultRecord {
    let mut record = MixedSessionBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        MixedSessionBenchShape::new(
            options.layer_count(),
            layer_plan,
            options.seq_len(),
            options.decode_len(),
            options.max_seq_len(),
            options.output_mode(),
        ),
        &result,
    )
    .with_output_checksum(checksum.0, checksum.1)
    .with_output_readback_bytes(output_readback_bytes);
    if let Some(allocation) = allocation {
        record = record.with_session_allocation(allocation);
    }
    record
}

fn bench_stateless_prefill(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    layer_plan: &str,
    prefix: &[u32],
    options: &CheckpointMixedSessionBenchOptions,
) -> Result<BenchResult> {
    run_benchmark(
        bench_case("stateless_prefill", layer_plan, options),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            black_box(run_stateless_prefill(runtime, model, prefix, options)?);
            Ok(())
        },
    )
}

fn bench_session_batched_prefill(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    layer_plan: &str,
    prefix: &[u32],
    options: &CheckpointMixedSessionBenchOptions,
) -> Result<BenchResult> {
    let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
    run_benchmark(
        bench_case("session_batched_prefill", layer_plan, options),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            black_box(run_session_prefill(&mut session, prefix, options)?);
            Ok(())
        },
    )
}

fn bench_session_decode(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    layer_plan: &str,
    prefix: &[u32],
    decode_token: u32,
    options: &CheckpointMixedSessionBenchOptions,
) -> Result<BenchResult> {
    let mut samples = Vec::with_capacity(options.bench_config().measure_iters());
    for _ in 0..options.bench_config().warmup_iters() {
        black_box(run_session_decode_after_prefill(
            runtime,
            model,
            prefix,
            decode_token,
            options,
        )?);
    }
    for _ in 0..options.bench_config().measure_iters() {
        let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
        black_box(run_session_prefill(&mut session, prefix, options)?);
        release_prefill_scratch_before_decode(&mut session, options);
        let started = Instant::now();
        black_box(run_session_decode(&mut session, decode_token, options)?);
        samples.push(started.elapsed());
    }
    BenchResult::from_samples(
        bench_case("session_decode", layer_plan, options),
        options.bench_config(),
        WorkloadEstimate::new(),
        &samples,
    )
}

fn bench_session_prefill_decode(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    layer_plan: &str,
    prefix: &[u32],
    decode_tokens: &[u32],
    options: &CheckpointMixedSessionBenchOptions,
) -> Result<BenchResult> {
    let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
    run_benchmark(
        bench_case("session_prefill_decode", layer_plan, options),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            black_box(run_session_prefill_decode_on_session(
                &mut session,
                prefix,
                decode_tokens,
                options,
            )?);
            Ok(())
        },
    )
}

fn run_stateless_prefill(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    options: &CheckpointMixedSessionBenchOptions,
) -> Result<Vec<f32>> {
    match options.output_mode() {
        "hidden" => {
            let embeddings = qwen_mlx_embed_tokens_metal_fused(runtime, prefix, model)?;
            qwen_mlx_model_hidden_metal_fused(runtime, &embeddings, model)
        }
        "last-logits" => qwen_mlx_prefill_last_logits_metal_fused(runtime, prefix, model),
        "logits" => qwen_mlx_prefill_logits_metal_fused(runtime, prefix, model),
        _ => unreachable!("validated session output mode"),
    }
}

fn run_session_prefill(
    session: &mut QwenMlxMetalSession<'_, '_>,
    prefix: &[u32],
    options: &CheckpointMixedSessionBenchOptions,
) -> Result<Vec<f32>> {
    match options.output_mode() {
        "hidden" => session.prefill_hidden_batched(prefix),
        "last-logits" => session.prefill_last_logits_batched(prefix),
        "logits" => session.prefill_logits_batched(prefix),
        _ => unreachable!("validated session output mode"),
    }
}

fn run_session_decode_after_prefill(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    decode_token: u32,
    options: &CheckpointMixedSessionBenchOptions,
) -> Result<Vec<f32>> {
    let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
    run_session_prefill(&mut session, prefix, options)?;
    release_prefill_scratch_before_decode(&mut session, options);
    run_session_decode(&mut session, decode_token, options)
}

fn run_session_prefill_decode_on_session(
    session: &mut QwenMlxMetalSession<'_, '_>,
    prefix: &[u32],
    decode_tokens: &[u32],
    options: &CheckpointMixedSessionBenchOptions,
) -> Result<Vec<f32>> {
    if options.release_prefill_scratch_before_decode() {
        run_session_prefill(session, prefix, options)?;
        release_prefill_scratch_before_decode(session, options);
        let (first_token, remaining_tokens) = decode_tokens
            .split_first()
            .expect("decode_len is validated as non-zero");
        let mut output = run_session_decode(session, *first_token, options)?;
        for token in remaining_tokens {
            output = run_session_decode(session, *token, options)?;
        }
        return Ok(output);
    }
    match options.output_mode() {
        "hidden" => session.prefill_decode_hidden_batched(prefix, decode_tokens),
        "last-logits" | "logits" => session.prefill_decode_logits_batched(prefix, decode_tokens),
        _ => unreachable!("validated session output mode"),
    }
}

fn run_session_decode(
    session: &mut QwenMlxMetalSession<'_, '_>,
    token: u32,
    options: &CheckpointMixedSessionBenchOptions,
) -> Result<Vec<f32>> {
    match options.output_mode() {
        "hidden" => session.decode_hidden(token),
        "last-logits" | "logits" => session.decode_logits(token),
        _ => unreachable!("validated session output mode"),
    }
}

fn release_prefill_scratch_before_decode(
    session: &mut QwenMlxMetalSession<'_, '_>,
    options: &CheckpointMixedSessionBenchOptions,
) -> usize {
    if options.release_prefill_scratch_before_decode() {
        session.release_prefill_scratch()
    } else {
        0
    }
}

fn bench_case(
    mode: &str,
    layer_plan: &str,
    options: &CheckpointMixedSessionBenchOptions,
) -> BenchCase {
    BenchCase::new(QWEN_MIXED_SESSION_OP, mode, options.shape(layer_plan))
}

fn load_mixed_session_model(
    shards: &SafeTensorsShardSet,
    mut config: QwenMlxConfig,
    layer_count: usize,
) -> Result<QwenMlxModelWeights> {
    if layer_count > config.text_config.layer_types.len() {
        return Err(RuntimeError::new(format!(
            "layer-count {layer_count} exceeds layer_types length {}",
            config.text_config.layer_types.len()
        ))
        .into());
    }
    config.text_config.num_hidden_layers = layer_count;
    config.text_config.layer_types.truncate(layer_count);
    load_qwen_mlx_model_weights_from_shards(shards, config)
}

fn layer_plan(model: &QwenMlxModelWeights) -> String {
    model
        .layers
        .iter()
        .map(|layer| match layer.kind() {
            QwenMlxLayerKind::LinearAttention => "linear",
            QwenMlxLayerKind::FullAttention => "full",
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn resolve_model_snapshot_dir(model_dir: &Path) -> Result<PathBuf> {
    if model_dir.join("config.json").is_file()
        && model_dir.join("model.safetensors.index.json").is_file()
    {
        return Ok(model_dir.to_path_buf());
    }
    let main_ref = model_dir.join("refs/main");
    if main_ref.is_file() {
        let revision = fs::read_to_string(&main_ref).map_err(|error| {
            RuntimeError::new(format!("failed to read {}: {error}", main_ref.display()))
        })?;
        let snapshot = model_dir.join("snapshots").join(revision.trim());
        if snapshot.join("config.json").is_file()
            && snapshot.join("model.safetensors.index.json").is_file()
        {
            return Ok(snapshot);
        }
    }
    Err(RuntimeError::new(format!(
        "model dir {} must be a snapshot with config.json/model.safetensors.index.json or a Hugging Face cache repo with refs/main",
        model_dir.display()
    ))
    .into())
}

fn token_ids(len: usize, start: u32) -> Vec<u32> {
    (0..len).map(|index| start + index as u32).collect()
}

fn checksum(values: &[f32]) -> (f64, f64) {
    values.iter().fold((0.0, 0.0), |(sum, abs_sum), value| {
        let value = f64::from(*value);
        (sum + value, abs_sum + value.abs())
    })
}

fn f32_readback_bytes(values: &[f32]) -> usize {
    std::mem::size_of_val(values)
}
