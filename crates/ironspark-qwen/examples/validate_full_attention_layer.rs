use std::env;
use std::fs;
use std::time::{Duration, Instant};

use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::forward::{
    qwen_full_attention_residual_metal_fused, qwen_full_attention_residual_reference,
    qwen_full_attention_transformer_block_metal_fused,
    qwen_full_attention_transformer_block_reference, QwenFullAttentionConfig,
};
use ironspark_qwen::loader::{
    load_qwen_mlx_full_attention_layer_dense_weights, load_qwen_mlx_full_attention_layer_q4,
    SafeTensorsHeader,
};
use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::bench::{run_benchmark, BenchCase, BenchConfig, WorkloadEstimate};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

const LAYER_BENCH_CONFIG: BenchConfig = BenchConfig::new(1, 3);

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.len() < 3 || args.len() > 5 {
        return Err(RuntimeError::new(format!(
            "usage: {} <config.json> <model.safetensors> [layer_index] [seq_len]",
            args.first()
                .map_or("validate_full_attention_layer", String::as_str)
        ))
        .into());
    }

    let config_json = fs::read_to_string(&args[1]).map_err(|error| {
        RuntimeError::new(format!("failed to read config {}: {error}", args[1]))
    })?;
    let config = QwenMlxConfig::from_json_str(&config_json)?;
    let attention_config = QwenFullAttentionConfig::from_text_config(&config.text_config)?;
    let header = SafeTensorsHeader::from_safetensors_file(&args[2])?;
    let layer_index = if let Some(raw) = args.get(3) {
        parse_usize(raw, "layer_index")?
    } else {
        first_full_attention_layer_index(&config)?
    };
    validate_full_attention_layer_kind(&config, layer_index)?;
    let seq_len = if let Some(raw) = args.get(4) {
        parse_usize(raw, "seq_len")?
    } else {
        2
    };
    if seq_len == 0 {
        return Err(RuntimeError::new("seq_len must be > 0").into());
    }

    let q4 = load_qwen_mlx_full_attention_layer_q4(
        &args[2],
        &header,
        layer_index,
        config.quantization.group_size,
        config.quantization.bits,
    )?;
    let dense = load_qwen_mlx_full_attention_layer_dense_weights(&args[2], &header, layer_index)?;
    let input = deterministic_input(seq_len, attention_config.hidden_size)?;
    let runtime = MetalRuntime::new()?;

    let attention_reference_started = Instant::now();
    let expected_attention =
        qwen_full_attention_residual_reference(&input, &q4, &dense, &attention_config)?;
    let attention_reference_elapsed = attention_reference_started.elapsed();
    let attention_metal_started = Instant::now();
    let actual_attention =
        qwen_full_attention_residual_metal_fused(&runtime, &input, &q4, &dense, &attention_config)?;
    let attention_metal_elapsed = attention_metal_started.elapsed();
    let attention_max_abs_diff = max_abs_diff(&actual_attention, &expected_attention)?;
    let tolerance = 1.0e-3_f32;
    if attention_max_abs_diff > tolerance {
        return Err(RuntimeError::new(format!(
            "full_attention residual slice mismatch: max_abs_diff={attention_max_abs_diff} tolerance={tolerance}"
        ))
        .into());
    }

    println!(
        "full_attention_residual_slice layer={layer_index} seq_len={seq_len} hidden_size={} max_abs_diff={attention_max_abs_diff} tolerance={tolerance} reference_us={:.3} metal_us={:.3}",
        attention_config.hidden_size,
        duration_to_us(attention_reference_elapsed),
        duration_to_us(attention_metal_elapsed)
    );

    let block_reference_started = Instant::now();
    let expected_block =
        qwen_full_attention_transformer_block_reference(&input, &q4, &dense, &attention_config)?;
    let block_reference_elapsed = block_reference_started.elapsed();
    let block_metal_started = Instant::now();
    let actual_block = qwen_full_attention_transformer_block_metal_fused(
        &runtime,
        &input,
        &q4,
        &dense,
        &attention_config,
    )?;
    let block_metal_elapsed = block_metal_started.elapsed();
    let block_max_abs_diff = max_abs_diff(&actual_block, &expected_block)?;
    if block_max_abs_diff > tolerance {
        return Err(RuntimeError::new(format!(
            "full_attention transformer block slice mismatch: max_abs_diff={block_max_abs_diff} tolerance={tolerance}"
        ))
        .into());
    }

    println!(
        "full_attention_transformer_block_slice layer={layer_index} seq_len={seq_len} hidden_size={} max_abs_diff={block_max_abs_diff} tolerance={tolerance} reference_us={:.3} metal_us={:.3}",
        attention_config.hidden_size,
        duration_to_us(block_reference_elapsed),
        duration_to_us(block_metal_elapsed)
    );
    let shape = format!(
        "layer={layer_index} seq_len={seq_len} hidden={}",
        attention_config.hidden_size
    );
    let benchmark = run_benchmark(
        BenchCase::new("qwen_full_attention_layer", "metal_residual", shape.clone()),
        LAYER_BENCH_CONFIG,
        WorkloadEstimate::new(),
        || {
            let output = qwen_full_attention_residual_metal_fused(
                &runtime,
                &input,
                &q4,
                &dense,
                &attention_config,
            )?;
            std::hint::black_box(output);
            Ok(())
        },
    )?;
    println!("{}", benchmark.to_line());
    let block_benchmark = run_benchmark(
        BenchCase::new("qwen_full_attention_block", "metal_fused", shape),
        LAYER_BENCH_CONFIG,
        WorkloadEstimate::new(),
        || {
            let output = qwen_full_attention_transformer_block_metal_fused(
                &runtime,
                &input,
                &q4,
                &dense,
                &attention_config,
            )?;
            std::hint::black_box(output);
            Ok(())
        },
    )?;
    println!("{}", block_benchmark.to_line());
    Ok(())
}

fn parse_usize(raw: &str, name: &str) -> Result<usize> {
    raw.parse::<usize>()
        .map_err(|error| RuntimeError::new(format!("failed to parse {name} {raw}: {error}")).into())
}

fn first_full_attention_layer_index(config: &QwenMlxConfig) -> Result<usize> {
    config
        .text_config
        .layer_types
        .iter()
        .position(|kind| kind == "full_attention")
        .ok_or_else(|| RuntimeError::new("config does not contain a full_attention layer").into())
}

fn validate_full_attention_layer_kind(config: &QwenMlxConfig, layer_index: usize) -> Result<()> {
    let Some(layer_type) = config.text_config.layer_types.get(layer_index) else {
        return Err(RuntimeError::new(format!(
            "layer_index {layer_index} is outside layer_types length {}",
            config.text_config.layer_types.len()
        ))
        .into());
    };
    if layer_type != "full_attention" {
        return Err(RuntimeError::new(format!(
            "layer_index {layer_index} has type {layer_type}, expected full_attention"
        ))
        .into());
    }
    Ok(())
}

fn deterministic_input(seq_len: usize, hidden_size: usize) -> Result<Vec<f32>> {
    let element_count = seq_len
        .checked_mul(hidden_size)
        .ok_or_else(|| RuntimeError::new("deterministic input element count overflow"))?;
    Ok((0..element_count)
        .map(|index| {
            let centered = (index % 97) as f32 - 48.0;
            centered / 48.0
        })
        .collect())
}

fn max_abs_diff(actual: &[f32], expected: &[f32]) -> Result<f32> {
    if actual.len() != expected.len() {
        return Err(RuntimeError::new(format!(
            "actual count {} does not match expected count {}",
            actual.len(),
            expected.len()
        ))
        .into());
    }
    Ok(actual
        .iter()
        .zip(expected.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max))
}

fn duration_to_us(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000_000.0
}
