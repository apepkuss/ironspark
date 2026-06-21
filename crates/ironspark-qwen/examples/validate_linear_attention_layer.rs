use std::env;
use std::fs;

use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::forward::QwenLinearAttentionConfig;
use ironspark_qwen::loader::{
    load_qwen_mlx_linear_attention_layer_dense_weights, load_qwen_mlx_linear_attention_layer_q4,
    LoadedMlxDenseTensor, LoadedMlxQ4AffineTensor, SafeTensorDType, SafeTensorsHeader,
};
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
    let header = SafeTensorsHeader::from_safetensors_file(&args[2])?;
    let layer_index = if let Some(raw) = args.get(3) {
        parse_usize(raw, "layer_index")?
    } else {
        first_linear_attention_layer_index(&config)?
    };
    validate_linear_attention_layer_kind(&config, layer_index)?;

    let q4 = load_qwen_mlx_linear_attention_layer_q4(
        &args[2],
        &header,
        layer_index,
        config.quantization.group_size,
        config.quantization.bits,
    )?;
    let dense = load_qwen_mlx_linear_attention_layer_dense_weights(&args[2], &header, layer_index)?;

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
    expect_dense_shape(
        "linear_attn.A_log",
        &dense.a_log,
        SafeTensorDType::F32,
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
    Ok(())
}

fn parse_usize(raw: &str, name: &str) -> Result<usize> {
    raw.parse::<usize>()
        .map_err(|error| RuntimeError::new(format!("failed to parse {name} {raw}: {error}")).into())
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
    if tensor.metadata.dtype != dtype {
        return Err(RuntimeError::new(format!(
            "{label} dtype {:?} does not match expected {dtype:?}",
            tensor.metadata.dtype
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
