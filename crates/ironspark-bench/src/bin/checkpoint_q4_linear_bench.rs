use std::env;
use std::path::{Path, PathBuf};

use ironspark_bench::{
    checkpoint_q4_linear_bench_usage, patterned_values, q4_linear_workload, BenchOutputFormat,
    BenchResultRecord, CheckpointQ4LinearBenchOptions, MetalQ4Kernel, METAL_BACKEND_ID,
    Q4_LINEAR_OP,
};
use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::loader::{load_mlx_q4_affine_tensor_by_name_from_shards, SafeTensorsShardSet};
use ironspark_runtime::backend::metal::{LinearQ4F32Dispatch, MetalRuntime};
use ironspark_runtime::bench::{run_benchmark, BenchCase};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", checkpoint_q4_linear_bench_usage());
        return Ok(());
    }
    let options = CheckpointQ4LinearBenchOptions::parse(args)?;
    let record = run_checkpoint_q4_linear_bench(&options)?;
    match options.output_format() {
        BenchOutputFormat::Line => {
            println!(
                "backend={} shape_name={} batch={} in_features={} out_features={} group_size={} mean_us={:.3} min_us={:.3} p50_us={:.3} p95_us={:.3} max_us={:.3}",
                METAL_BACKEND_ID,
                options.tensor_name(),
                options.batch_size(),
                record.in_features(),
                record.out_features(),
                record.group_size(),
                record.latency_us().mean,
                record.latency_us().min,
                record.latency_us().p50,
                record.latency_us().p95,
                record.latency_us().max,
            );
        }
        BenchOutputFormat::Json => println!("{}", record.to_json_line()?),
    }
    Ok(())
}

fn run_checkpoint_q4_linear_bench(
    options: &CheckpointQ4LinearBenchOptions,
) -> Result<BenchResultRecord> {
    let model_dir = resolve_model_snapshot_dir(options.model_dir())?;
    let config = read_qwen_config(&model_dir)?;
    let index_path = model_dir.join("model.safetensors.index.json");
    let shards = SafeTensorsShardSet::from_index_file(&index_path)?;
    let q4_weight = load_mlx_q4_affine_tensor_by_name_from_shards(
        &shards,
        options.tensor_name(),
        config.quantization.group_size,
        config.quantization.bits,
    )?;

    let runtime = MetalRuntime::new()?;
    let batch_size = options.batch_size();
    let in_features = q4_weight.matrix.in_features();
    let out_features = q4_weight.matrix.out_features();
    let group_size = q4_weight.matrix.group_size();
    let groups_per_row = q4_weight.matrix.groups_per_row();
    let input_values = patterned_values(batch_size * in_features, 0.00390625);
    let q4_metal_weight = runtime.upload_q4_affine(&q4_weight.matrix)?;
    let input = runtime.buffer_from_f32_slice(&input_values)?;
    let output = runtime.alloc_buffer(batch_size * out_features * std::mem::size_of::<f32>())?;
    let dispatch = LinearQ4F32Dispatch {
        batch_size,
        in_features,
        out_features,
        group_size,
        groups_per_row,
    };
    let explicit_split_count = match options.kernel() {
        MetalQ4Kernel::QmvFastSplitK3 => Some(3_usize),
        MetalQ4Kernel::QmvFastSplitK5 => Some(5_usize),
        MetalQ4Kernel::QmvFastSplitK6 => Some(6_usize),
        _ => None,
    };
    let split_partial_output = if let Some(split_count) = explicit_split_count {
        let partial_elements = split_count
            .checked_mul(batch_size)
            .and_then(|value| value.checked_mul(out_features))
            .ok_or_else(|| RuntimeError::new("checkpoint qmv_fast split-K partial overflow"))?;
        let partial_bytes = partial_elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                RuntimeError::new("checkpoint qmv_fast split-K partial byte overflow")
            })?;
        Some(runtime.alloc_buffer(partial_bytes)?)
    } else {
        None
    };

    let result = run_benchmark(
        BenchCase::new(
            Q4_LINEAR_OP,
            format!("metal_checkpoint_{}", options.kernel().as_str()),
            checkpoint_shape_string(
                options.tensor_name(),
                batch_size,
                in_features,
                out_features,
                group_size,
            ),
        ),
        options.bench_config(),
        q4_linear_workload(batch_size, in_features, out_features, group_size),
        || {
            let mut commands = runtime.begin_commands()?;
            match options.kernel() {
                MetalQ4Kernel::Optimized => {
                    if group_size == 64
                        && in_features.is_multiple_of(512)
                        && out_features.is_multiple_of(16)
                    {
                        commands.encode_linear_q4_f32_qmv_fast(
                            &input,
                            &q4_metal_weight,
                            None,
                            &output,
                            dispatch,
                        )?;
                    } else {
                        commands.encode_linear_q4_f32(
                            &input,
                            &q4_metal_weight,
                            None,
                            &output,
                            dispatch,
                        )?;
                    }
                }
                MetalQ4Kernel::QmvFast => {
                    commands.encode_linear_q4_f32_qmv_fast(
                        &input,
                        &q4_metal_weight,
                        None,
                        &output,
                        dispatch,
                    )?;
                }
                MetalQ4Kernel::QmvFastB2 => {
                    commands.encode_linear_q4_f32_qmv_fast_b2(
                        &input,
                        &q4_metal_weight,
                        None,
                        &output,
                        dispatch,
                    )?;
                }
                MetalQ4Kernel::QmvFastB4 => {
                    commands.encode_linear_q4_f32_qmv_fast_b4(
                        &input,
                        &q4_metal_weight,
                        None,
                        &output,
                        dispatch,
                    )?;
                }
                MetalQ4Kernel::QmvFastSplitK3
                | MetalQ4Kernel::QmvFastSplitK5
                | MetalQ4Kernel::QmvFastSplitK6 => {
                    let split_count = explicit_split_count.expect("explicit split-K count");
                    let partial_output = split_partial_output
                        .as_ref()
                        .expect("split-K partial output buffer");
                    commands.encode_linear_q4_f32_qmv_fast_splitk(
                        &input,
                        &q4_metal_weight,
                        partial_output,
                        dispatch,
                        split_count,
                    )?;
                    commands.encode_linear_q4_f32_qmv_fast_splitk_reduce(
                        partial_output,
                        None,
                        &output,
                        batch_size,
                        out_features,
                        split_count,
                    )?;
                }
                MetalQ4Kernel::Baseline => {
                    commands.encode_linear_q4_f32(
                        &input,
                        &q4_metal_weight,
                        None,
                        &output,
                        dispatch,
                    )?;
                }
            }
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;

    Ok(BenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        options.tensor_name(),
        batch_size,
        in_features,
        out_features,
        group_size,
        &result,
    ))
}

fn read_qwen_config(model_dir: &Path) -> Result<QwenMlxConfig> {
    let config_path = model_dir.join("config.json");
    let json = std::fs::read_to_string(&config_path).map_err(|error| {
        RuntimeError::new(format!(
            "failed to read Qwen config {}: {error}",
            config_path.display()
        ))
    })?;
    QwenMlxConfig::from_json_str(&json)
}

fn resolve_model_snapshot_dir(model_dir: &Path) -> Result<PathBuf> {
    if model_dir.join("config.json").exists()
        && model_dir.join("model.safetensors.index.json").exists()
    {
        return Ok(model_dir.to_path_buf());
    }

    let main_ref = model_dir.join("refs").join("main");
    if main_ref.exists() {
        let revision = std::fs::read_to_string(&main_ref).map_err(|error| {
            RuntimeError::new(format!(
                "failed to read model ref {}: {error}",
                main_ref.display()
            ))
        })?;
        let snapshot = model_dir.join("snapshots").join(revision.trim());
        if snapshot.join("config.json").exists()
            && snapshot.join("model.safetensors.index.json").exists()
        {
            return Ok(snapshot);
        }
    }

    Err(RuntimeError::new(format!(
        "model dir {} must be a snapshot with config.json and model.safetensors.index.json, or a Hugging Face cache repo with refs/main",
        model_dir.display()
    ))
    .into())
}

fn checkpoint_shape_string(
    tensor_name: &str,
    batch_size: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
) -> String {
    format!(
        "{tensor_name}:[{batch_size},{in_features}]xq4[{out_features},{in_features}],g={group_size}"
    )
}
