use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::forward::{
    qwen_linear_attention_decode_metal_cached, qwen_linear_attention_decode_reference,
    qwen_linear_attention_metal_fused, qwen_linear_attention_qkv_conv_metal_fused,
    qwen_linear_attention_reference, qwen_linear_attention_transformer_block_decode_metal_cached,
    qwen_linear_attention_transformer_block_decode_reference,
    qwen_linear_attention_transformer_block_metal_fused,
    qwen_linear_attention_transformer_block_reference, QwenLinearAttentionConfig,
};
use ironspark_qwen::kv_cache::{QwenLinearAttentionCache, QwenLinearAttentionMetalCache};
use ironspark_qwen::loader::{
    load_qwen_mlx_linear_attention_layer_dense_weights,
    load_qwen_mlx_linear_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_linear_attention_layer_q4, load_qwen_mlx_linear_attention_layer_q4_from_shards,
    LoadedMlxDenseTensor, LoadedMlxQ4AffineTensor, SafeTensorDType, SafeTensorsHeader,
    SafeTensorsShardSet,
};
use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.len() < 3 || args.len() > 4 {
        return Err(RuntimeError::new(format!(
            "usage: {} <config.json> <model.safetensors> [layer_index]",
            args.first()
                .map_or("validate_linear_attention_layer", String::as_str)
        ))
        .into());
    }

    let config_json = fs::read_to_string(&args[1]).map_err(|error| {
        RuntimeError::new(format!("failed to read config {}: {error}", args[1]))
    })?;
    let config = QwenMlxConfig::from_json_str(&config_json)?;
    let linear_config = QwenLinearAttentionConfig::from_text_config(&config.text_config)?;
    let layer_index = if let Some(raw) = args.get(3) {
        parse_usize(raw, "layer_index")?
    } else {
        first_linear_attention_layer_index(&config)?
    };
    validate_linear_attention_layer_kind(&config, layer_index)?;
    let weights_path = Path::new(&args[2]);
    let (q4, dense) = if is_safetensors_index_path(weights_path) {
        let shards = SafeTensorsShardSet::from_index_file(weights_path)?;
        (
            load_qwen_mlx_linear_attention_layer_q4_from_shards(
                &shards,
                layer_index,
                config.quantization.group_size,
                config.quantization.bits,
            )?,
            load_qwen_mlx_linear_attention_layer_dense_weights_from_shards(&shards, layer_index)?,
        )
    } else {
        let header = SafeTensorsHeader::from_safetensors_file(weights_path)?;
        (
            load_qwen_mlx_linear_attention_layer_q4(
                weights_path,
                &header,
                layer_index,
                config.quantization.group_size,
                config.quantization.bits,
            )?,
            load_qwen_mlx_linear_attention_layer_dense_weights(weights_path, &header, layer_index)?,
        )
    };

    expect_q4_shape(
        "in_proj_qkv",
        &q4.in_proj_qkv,
        linear_config.qkv_features,
        linear_config.hidden_size,
    )?;
    expect_q4_shape(
        "in_proj_z",
        &q4.in_proj_z,
        linear_config.value_features,
        linear_config.hidden_size,
    )?;
    expect_q4_shape(
        "in_proj_a",
        &q4.in_proj_a,
        linear_config.gate_features,
        linear_config.hidden_size,
    )?;
    expect_q4_shape(
        "in_proj_b",
        &q4.in_proj_b,
        linear_config.gate_features,
        linear_config.hidden_size,
    )?;
    expect_q4_shape(
        "out_proj",
        &q4.out_proj,
        linear_config.hidden_size,
        linear_config.value_features,
    )?;
    expect_q4_shape(
        "mlp.gate_proj",
        &q4.mlp.gate_proj,
        linear_config.intermediate_size,
        linear_config.hidden_size,
    )?;
    expect_q4_shape(
        "mlp.up_proj",
        &q4.mlp.up_proj,
        linear_config.intermediate_size,
        linear_config.hidden_size,
    )?;
    expect_q4_shape(
        "mlp.down_proj",
        &q4.mlp.down_proj,
        linear_config.hidden_size,
        linear_config.intermediate_size,
    )?;

    expect_dense_shape(
        "input_layernorm.weight",
        &dense.input_layernorm_weight,
        SafeTensorDType::BF16,
        &[linear_config.hidden_size],
    )?;
    expect_dense_shape(
        "post_attention_layernorm.weight",
        &dense.post_attention_layernorm_weight,
        SafeTensorDType::BF16,
        &[linear_config.hidden_size],
    )?;
    expect_dense_shape_one_of(
        "linear_attn.A_log",
        &dense.a_log,
        &[SafeTensorDType::F32, SafeTensorDType::BF16],
        &[linear_config.gate_features],
    )?;
    expect_dense_shape(
        "linear_attn.conv1d.weight",
        &dense.conv1d_weight,
        SafeTensorDType::BF16,
        &[linear_config.qkv_features, linear_config.conv_kernel_dim, 1],
    )?;
    expect_dense_shape(
        "linear_attn.dt_bias",
        &dense.dt_bias,
        SafeTensorDType::BF16,
        &[linear_config.gate_features],
    )?;
    expect_dense_shape(
        "linear_attn.norm.weight",
        &dense.linear_attn_norm_weight,
        SafeTensorDType::BF16,
        &[linear_config.linear_norm_features],
    )?;

    println!(
        "linear_attention_layer layer={layer_index} hidden_size={} key_value_features={} value_features={} qkv_features={} gate_features={} conv_kernel_dim={} linear_norm_features={}",
        linear_config.hidden_size,
        linear_config.key_value_features,
        linear_config.value_features,
        linear_config.qkv_features,
        linear_config.gate_features,
        linear_config.conv_kernel_dim,
        linear_config.linear_norm_features
    );
    print_q4("in_proj_qkv", &q4.in_proj_qkv);
    print_q4("in_proj_z", &q4.in_proj_z);
    print_q4("in_proj_a", &q4.in_proj_a);
    print_q4("in_proj_b", &q4.in_proj_b);
    print_q4("out_proj", &q4.out_proj);
    print_q4("mlp.gate_proj", &q4.mlp.gate_proj);
    print_q4("mlp.up_proj", &q4.mlp.up_proj);
    print_q4("mlp.down_proj", &q4.mlp.down_proj);
    print_dense("input_layernorm.weight", &dense.input_layernorm_weight);
    print_dense(
        "post_attention_layernorm.weight",
        &dense.post_attention_layernorm_weight,
    );
    print_dense("linear_attn.A_log", &dense.a_log);
    print_dense("linear_attn.conv1d.weight", &dense.conv1d_weight);
    print_dense("linear_attn.dt_bias", &dense.dt_bias);
    print_dense("linear_attn.norm.weight", &dense.linear_attn_norm_weight);

    let probe_seq_len = 2;
    let probe_input = deterministic_probe_input(probe_seq_len, linear_config.hidden_size)?;
    let started = Instant::now();
    let probe_output = qwen_linear_attention_reference(&probe_input, &q4, &dense, &linear_config)?;
    let elapsed = started.elapsed();
    let stats = tensor_stats(&probe_output)?;
    println!(
        "linear_attention_reference_probe layer={layer_index} seq_len={probe_seq_len} output_count={} finite=true min={:.7} max={:.7} checksum={:.7} first8={:?} elapsed_us={}",
        probe_output.len(),
        stats.min,
        stats.max,
        stats.checksum,
        first_values(&probe_output, 8),
        elapsed.as_micros()
    );

    let runtime = MetalRuntime::new()?;
    let qkv_conv_started = Instant::now();
    let qkv_conv_output = qwen_linear_attention_qkv_conv_metal_fused(
        &runtime,
        &probe_input,
        &q4,
        &dense,
        &linear_config,
    )?;
    let qkv_conv_elapsed = qkv_conv_started.elapsed();
    let qkv_conv_stats = tensor_stats(&qkv_conv_output)?;
    println!(
        "linear_attention_qkv_conv_metal_probe layer={layer_index} seq_len={probe_seq_len} output_count={} finite=true min={:.7} max={:.7} checksum={:.7} first8={:?} elapsed_us={}",
        qkv_conv_output.len(),
        qkv_conv_stats.min,
        qkv_conv_stats.max,
        qkv_conv_stats.checksum,
        first_values(&qkv_conv_output, 8),
        qkv_conv_elapsed.as_micros()
    );

    let metal_started = Instant::now();
    let metal_output =
        qwen_linear_attention_metal_fused(&runtime, &probe_input, &q4, &dense, &linear_config)?;
    let metal_elapsed = metal_started.elapsed();
    let metal_stats = tensor_stats(&metal_output)?;
    let attention_max_abs_diff = max_abs_diff(&metal_output, &probe_output)?;
    let tolerance = 1.0e-3_f32;
    if attention_max_abs_diff > tolerance {
        return Err(RuntimeError::new(format!(
            "linear attention metal probe mismatch: max_abs_diff={attention_max_abs_diff} tolerance={tolerance}"
        ))
        .into());
    }
    println!(
        "linear_attention_metal_probe layer={layer_index} seq_len={probe_seq_len} output_count={} finite=true min={:.7} max={:.7} checksum={:.7} first8={:?} max_abs_diff={:.7} tolerance={:.7} elapsed_us={}",
        metal_output.len(),
        metal_stats.min,
        metal_stats.max,
        metal_stats.checksum,
        first_values(&metal_output, 8),
        attention_max_abs_diff,
        tolerance,
        metal_elapsed.as_micros()
    );

    let block_reference_started = Instant::now();
    let block_reference = qwen_linear_attention_transformer_block_reference(
        &probe_input,
        &q4,
        &dense,
        &linear_config,
    )?;
    let block_reference_elapsed = block_reference_started.elapsed();
    let block_metal_started = Instant::now();
    let block_metal = qwen_linear_attention_transformer_block_metal_fused(
        &runtime,
        &probe_input,
        &q4,
        &dense,
        &linear_config,
    )?;
    let block_metal_elapsed = block_metal_started.elapsed();
    let block_max_abs_diff = max_abs_diff(&block_metal, &block_reference)?;
    if block_max_abs_diff > tolerance {
        return Err(RuntimeError::new(format!(
            "linear attention block metal mismatch: max_abs_diff={block_max_abs_diff} tolerance={tolerance}"
        ))
        .into());
    }
    let block_stats = tensor_stats(&block_metal)?;
    println!(
        "linear_attention_block_metal_probe layer={layer_index} seq_len={probe_seq_len} output_count={} finite=true min={:.7} max={:.7} checksum={:.7} first8={:?} max_abs_diff={:.7} tolerance={:.7} reference_us={} metal_us={}",
        block_metal.len(),
        block_stats.min,
        block_stats.max,
        block_stats.checksum,
        first_values(&block_metal, 8),
        block_max_abs_diff,
        tolerance,
        block_reference_elapsed.as_micros(),
        block_metal_elapsed.as_micros()
    );

    let mut reference_decode_cache = QwenLinearAttentionCache::new(
        linear_config.num_key_heads,
        linear_config.num_value_heads,
        linear_config.key_head_dim,
        linear_config.value_head_dim,
        linear_config.qkv_features,
        linear_config.conv_kernel_dim,
    )?;
    let mut metal_decode_cache = QwenLinearAttentionMetalCache::new(
        &runtime,
        linear_config.num_key_heads,
        linear_config.num_value_heads,
        linear_config.key_head_dim,
        linear_config.value_head_dim,
        linear_config.qkv_features,
        linear_config.conv_kernel_dim,
    )?;
    let mut reference_decode = Vec::with_capacity(probe_output.len());
    let mut metal_decode = Vec::with_capacity(probe_output.len());
    let decode_started = Instant::now();
    for token in probe_input.chunks_exact(linear_config.hidden_size) {
        reference_decode.extend(qwen_linear_attention_decode_reference(
            token,
            &q4,
            &dense,
            &linear_config,
            &mut reference_decode_cache,
        )?);
        metal_decode.extend(qwen_linear_attention_decode_metal_cached(
            &runtime,
            token,
            &q4,
            &dense,
            &linear_config,
            &mut metal_decode_cache,
        )?);
    }
    let decode_elapsed = decode_started.elapsed();
    let reference_decode_max_abs_diff = max_abs_diff(&reference_decode, &probe_output)?;
    let metal_decode_max_abs_diff = max_abs_diff(&metal_decode, &probe_output)?;
    if reference_decode_max_abs_diff > tolerance || metal_decode_max_abs_diff > tolerance {
        return Err(RuntimeError::new(format!(
            "linear attention decode mismatch: reference_max_abs_diff={reference_decode_max_abs_diff} metal_max_abs_diff={metal_decode_max_abs_diff} tolerance={tolerance}"
        ))
        .into());
    }
    println!(
        "linear_attention_decode_probe layer={layer_index} seq_len={probe_seq_len} reference_max_abs_diff={:.7} metal_max_abs_diff={:.7} tolerance={:.7} elapsed_us={}",
        reference_decode_max_abs_diff,
        metal_decode_max_abs_diff,
        tolerance,
        decode_elapsed.as_micros()
    );

    let mut reference_block_decode_cache = QwenLinearAttentionCache::new(
        linear_config.num_key_heads,
        linear_config.num_value_heads,
        linear_config.key_head_dim,
        linear_config.value_head_dim,
        linear_config.qkv_features,
        linear_config.conv_kernel_dim,
    )?;
    let mut metal_block_decode_cache = QwenLinearAttentionMetalCache::new(
        &runtime,
        linear_config.num_key_heads,
        linear_config.num_value_heads,
        linear_config.key_head_dim,
        linear_config.value_head_dim,
        linear_config.qkv_features,
        linear_config.conv_kernel_dim,
    )?;
    let mut reference_block_decode = Vec::with_capacity(block_reference.len());
    let mut metal_block_decode = Vec::with_capacity(block_reference.len());
    let block_decode_started = Instant::now();
    for token in probe_input.chunks_exact(linear_config.hidden_size) {
        reference_block_decode.extend(qwen_linear_attention_transformer_block_decode_reference(
            token,
            &q4,
            &dense,
            &linear_config,
            &mut reference_block_decode_cache,
        )?);
        metal_block_decode.extend(qwen_linear_attention_transformer_block_decode_metal_cached(
            &runtime,
            token,
            &q4,
            &dense,
            &linear_config,
            &mut metal_block_decode_cache,
        )?);
    }
    let block_decode_elapsed = block_decode_started.elapsed();
    let reference_block_decode_max_abs_diff =
        max_abs_diff(&reference_block_decode, &block_reference)?;
    let metal_block_decode_max_abs_diff = max_abs_diff(&metal_block_decode, &block_reference)?;
    if reference_block_decode_max_abs_diff > tolerance
        || metal_block_decode_max_abs_diff > tolerance
    {
        return Err(RuntimeError::new(format!(
            "linear attention block decode mismatch: reference_max_abs_diff={reference_block_decode_max_abs_diff} metal_max_abs_diff={metal_block_decode_max_abs_diff} tolerance={tolerance}"
        ))
        .into());
    }
    println!(
        "linear_attention_block_decode_probe layer={layer_index} seq_len={probe_seq_len} reference_max_abs_diff={:.7} metal_max_abs_diff={:.7} tolerance={:.7} elapsed_us={}",
        reference_block_decode_max_abs_diff,
        metal_block_decode_max_abs_diff,
        tolerance,
        block_decode_elapsed.as_micros()
    );
    Ok(())
}

fn parse_usize(raw: &str, name: &str) -> Result<usize> {
    raw.parse::<usize>()
        .map_err(|error| RuntimeError::new(format!("failed to parse {name} {raw}: {error}")).into())
}

fn is_safetensors_index_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".index.json"))
}

fn first_linear_attention_layer_index(config: &QwenMlxConfig) -> Result<usize> {
    config
        .text_config
        .layer_types
        .iter()
        .position(|kind| kind == "linear_attention")
        .ok_or_else(|| RuntimeError::new("config does not contain a linear_attention layer").into())
}

fn validate_linear_attention_layer_kind(config: &QwenMlxConfig, layer_index: usize) -> Result<()> {
    let Some(layer_type) = config.text_config.layer_types.get(layer_index) else {
        return Err(RuntimeError::new(format!(
            "layer_index {layer_index} is outside layer_types length {}",
            config.text_config.layer_types.len()
        ))
        .into());
    };
    if layer_type != "linear_attention" {
        return Err(RuntimeError::new(format!(
            "layer_index {layer_index} has type {layer_type}, expected linear_attention"
        ))
        .into());
    }
    Ok(())
}

fn expect_q4_shape(
    label: &str,
    tensor: &LoadedMlxQ4AffineTensor,
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    if tensor.matrix.out_features() != out_features || tensor.matrix.in_features() != in_features {
        return Err(RuntimeError::new(format!(
            "{label} shape [{},{}] does not match expected [{out_features},{in_features}]",
            tensor.matrix.out_features(),
            tensor.matrix.in_features()
        ))
        .into());
    }
    Ok(())
}

fn expect_dense_shape(
    label: &str,
    tensor: &LoadedMlxDenseTensor,
    dtype: SafeTensorDType,
    shape: &[usize],
) -> Result<()> {
    expect_dense_shape_one_of(label, tensor, &[dtype], shape)
}

fn expect_dense_shape_one_of(
    label: &str,
    tensor: &LoadedMlxDenseTensor,
    dtypes: &[SafeTensorDType],
    shape: &[usize],
) -> Result<()> {
    if !dtypes.contains(&tensor.metadata.dtype) {
        return Err(RuntimeError::new(format!(
            "{label} dtype {:?} does not match expected one of {dtypes:?}",
            tensor.metadata.dtype,
        ))
        .into());
    }
    if tensor.metadata.shape != shape {
        return Err(RuntimeError::new(format!(
            "{label} shape {:?} does not match expected {shape:?}",
            tensor.metadata.shape
        ))
        .into());
    }
    Ok(())
}

fn print_q4(label: &str, tensor: &LoadedMlxQ4AffineTensor) {
    println!(
        "q4 name={label} logical_shape=[{},{}] weight_u32_shape=[{},{}] groups_per_row={}",
        tensor.matrix.out_features(),
        tensor.matrix.in_features(),
        tensor.metadata.out_features,
        tensor.metadata.weight_words_per_row,
        tensor.metadata.groups_per_row
    );
}

fn print_dense(label: &str, tensor: &LoadedMlxDenseTensor) {
    println!(
        "dense name={label} dtype={:?} shape={:?}",
        tensor.metadata.dtype, tensor.metadata.shape
    );
}

fn deterministic_probe_input(seq_len: usize, hidden_size: usize) -> Result<Vec<f32>> {
    let count = seq_len
        .checked_mul(hidden_size)
        .ok_or_else(|| RuntimeError::new("probe input element count overflow"))?;
    Ok((0..count)
        .map(|index| {
            let centered = (index.wrapping_mul(37) % 257) as f32 - 128.0;
            centered / 128.0
        })
        .collect())
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TensorStats {
    min: f32,
    max: f32,
    checksum: f32,
}

fn tensor_stats(values: &[f32]) -> Result<TensorStats> {
    let Some((&first, tail)) = values.split_first() else {
        return Err(RuntimeError::new("probe output must not be empty").into());
    };
    if !first.is_finite() {
        return Err(RuntimeError::new("probe output contains non-finite values").into());
    }
    let mut min = first;
    let mut max = first;
    let mut checksum = first;
    for (index, value) in tail.iter().enumerate() {
        if !value.is_finite() {
            return Err(RuntimeError::new("probe output contains non-finite values").into());
        }
        min = min.min(*value);
        max = max.max(*value);
        checksum += *value * ((index + 2) as f32);
    }
    Ok(TensorStats { min, max, checksum })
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

fn first_values(values: &[f32], count: usize) -> Vec<f32> {
    values.iter().take(count).copied().collect()
}
