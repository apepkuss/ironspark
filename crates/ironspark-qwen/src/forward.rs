//! Qwen reference forward helpers.

use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::tensor::Tensor;
use ironspark_runtime::Result;

use crate::loader::{LoadedMlxDenseTensor, QwenMlxMlpQ4Weights};

pub fn qwen_post_attention_mlp_residual_reference(
    input: &[f32],
    norm_weight: &LoadedMlxDenseTensor,
    mlp: &QwenMlxMlpQ4Weights,
    epsilon: f32,
) -> Result<Vec<f32>> {
    let normed = qwen_rms_norm_reference(input, norm_weight, epsilon)?;
    let mlp_output = qwen_mlp_reference(&normed, mlp)?;
    if mlp_output.len() != input.len() {
        return Err(RuntimeError::new(format!(
            "qwen_post_attention_mlp_residual_reference output count {} does not match residual count {}",
            mlp_output.len(),
            input.len()
        ))
        .into());
    }
    Ok(input
        .iter()
        .zip(mlp_output.iter())
        .map(|(residual, mlp)| residual + mlp)
        .collect())
}

pub fn qwen_post_attention_mlp_residual_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    norm_weight: &LoadedMlxDenseTensor,
    mlp: &QwenMlxMlpQ4Weights,
    epsilon: f32,
) -> Result<Vec<f32>> {
    let (batch_size, hidden_size) = validate_rms_norm_inputs(
        input,
        norm_weight,
        "qwen_post_attention_mlp_residual_metal_fused",
    )?;
    let input_tensor = runtime.tensor_from_f32_slice([batch_size, hidden_size], input)?;
    let weight_tensor = runtime.tensor_from_f32_slice([hidden_size], &norm_weight.values)?;
    let normed = runtime.rms_norm_f32(&input_tensor, &weight_tensor, epsilon)?;
    let mlp_output = qwen_mlp_metal_fused_tensor(runtime, &normed, mlp)?;
    let output = runtime.add_f32(&input_tensor, &mlp_output)?;
    output.read_f32()
}

pub fn qwen_mlp_reference(input: &[f32], mlp: &QwenMlxMlpQ4Weights) -> Result<Vec<f32>> {
    let hidden_size = mlp.gate_proj.matrix.in_features();
    validate_mlp_shapes(mlp, hidden_size, "qwen_mlp_reference")?;
    let batch_size = validate_batched_input(input, hidden_size, "qwen_mlp_reference")?;
    let gate = mlp
        .gate_proj
        .matrix
        .linear_f32_reference(input, batch_size, None)?;
    let up = mlp
        .up_proj
        .matrix
        .linear_f32_reference(input, batch_size, None)?;
    let activated = gate
        .iter()
        .zip(up.iter())
        .map(|(gate, up)| silu(*gate) * up)
        .collect::<Vec<_>>();
    mlp.down_proj
        .matrix
        .linear_f32_reference(&activated, batch_size, None)
}

pub fn qwen_mlp_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    mlp: &QwenMlxMlpQ4Weights,
) -> Result<Vec<f32>> {
    let hidden_size = mlp.gate_proj.matrix.in_features();
    validate_mlp_shapes(mlp, hidden_size, "qwen_mlp_metal_fused")?;
    let batch_size = validate_batched_input(input, hidden_size, "qwen_mlp_metal_fused")?;
    let input_tensor = runtime.tensor_from_f32_slice([batch_size, hidden_size], input)?;
    let output = qwen_mlp_metal_fused_tensor(runtime, &input_tensor, mlp)?;
    output.read_f32()
}

fn qwen_mlp_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    mlp: &QwenMlxMlpQ4Weights,
) -> Result<Tensor<'rt>> {
    let hidden_size = mlp.gate_proj.matrix.in_features();
    validate_mlp_shapes(mlp, hidden_size, "qwen_mlp_metal_fused")?;
    validate_mlp_tensor_input(input, hidden_size, "qwen_mlp_metal_fused")?;
    let gate_weight = runtime.upload_q4_affine(&mlp.gate_proj.matrix)?;
    let up_weight = runtime.upload_q4_affine(&mlp.up_proj.matrix)?;
    let gate_tensor = runtime.linear_q4_fused(input, &gate_weight, None)?;
    let up_tensor = runtime.linear_q4_fused(input, &up_weight, None)?;
    let activated_tensor = runtime.silu_mul_f32(&gate_tensor, &up_tensor)?;
    let down_weight = runtime.upload_q4_affine(&mlp.down_proj.matrix)?;
    runtime.linear_q4_fused(&activated_tensor, &down_weight, None)
}

pub fn qwen_rms_norm_reference(
    input: &[f32],
    weight: &LoadedMlxDenseTensor,
    epsilon: f32,
) -> Result<Vec<f32>> {
    let (_, hidden_size) = validate_rms_norm_inputs(input, weight, "qwen_rms_norm_reference")?;
    Ok(input
        .chunks_exact(hidden_size)
        .flat_map(|row| {
            let mean_square =
                row.iter().map(|value| value * value).sum::<f32>() / hidden_size as f32;
            let scale = (mean_square + epsilon).sqrt().recip();
            row.iter()
                .zip(weight.values.iter())
                .map(move |(value, weight)| value * scale * weight)
        })
        .collect())
}

fn validate_rms_norm_inputs(
    input: &[f32],
    weight: &LoadedMlxDenseTensor,
    op: &str,
) -> Result<(usize, usize)> {
    if weight.metadata.shape.len() != 1 {
        return Err(RuntimeError::new(format!(
            "{op} weight shape {:?} must be rank 1",
            weight.metadata.shape
        ))
        .into());
    }
    let hidden_size = weight.metadata.shape[0];
    if hidden_size == 0 {
        return Err(RuntimeError::new(format!("{op} hidden size must be > 0")).into());
    }
    if weight.values.len() != hidden_size {
        return Err(RuntimeError::new(format!(
            "{op} weight count {} does not match hidden size {hidden_size}",
            weight.values.len()
        ))
        .into());
    }
    if !input.len().is_multiple_of(hidden_size) {
        return Err(RuntimeError::new(format!(
            "{op} input count {} is not divisible by hidden size {hidden_size}",
            input.len()
        ))
        .into());
    }
    Ok((input.len() / hidden_size, hidden_size))
}

fn validate_mlp_shapes(mlp: &QwenMlxMlpQ4Weights, hidden_size: usize, op: &str) -> Result<()> {
    if hidden_size == 0 {
        return Err(RuntimeError::new(format!("{op} hidden size must be > 0")).into());
    }
    if mlp.up_proj.matrix.in_features() != hidden_size {
        return Err(RuntimeError::new(format!(
            "{op} up_proj in_features {} does not match hidden size {hidden_size}",
            mlp.up_proj.matrix.in_features()
        ))
        .into());
    }
    let intermediate_size = mlp.gate_proj.matrix.out_features();
    if mlp.up_proj.matrix.out_features() != intermediate_size {
        return Err(RuntimeError::new(format!(
            "{op} up_proj out_features {} does not match gate_proj out_features {intermediate_size}",
            mlp.up_proj.matrix.out_features()
        ))
        .into());
    }
    if mlp.down_proj.matrix.in_features() != intermediate_size {
        return Err(RuntimeError::new(format!(
            "{op} down_proj in_features {} does not match intermediate size {intermediate_size}",
            mlp.down_proj.matrix.in_features()
        ))
        .into());
    }
    if mlp.down_proj.matrix.out_features() != hidden_size {
        return Err(RuntimeError::new(format!(
            "{op} down_proj out_features {} does not match hidden size {hidden_size}",
            mlp.down_proj.matrix.out_features()
        ))
        .into());
    }
    Ok(())
}

fn validate_batched_input(input: &[f32], hidden_size: usize, op: &str) -> Result<usize> {
    if !input.len().is_multiple_of(hidden_size) {
        return Err(RuntimeError::new(format!(
            "{op} input count {} is not divisible by hidden size {hidden_size}",
            input.len()
        ))
        .into());
    }
    Ok(input.len() / hidden_size)
}

fn validate_mlp_tensor_input(input: &Tensor<'_>, hidden_size: usize, op: &str) -> Result<usize> {
    let dims = input.shape().dims();
    if dims.len() != 2 {
        return Err(RuntimeError::new(format!("{op} input must have rank 2, got {dims:?}")).into());
    }
    if dims[1] != hidden_size {
        return Err(RuntimeError::new(format!(
            "{op} input hidden size {} does not match expected {hidden_size}",
            dims[1]
        ))
        .into());
    }
    Ok(dims[0])
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}
