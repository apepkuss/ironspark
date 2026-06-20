//! Qwen reference forward helpers.

use ironspark_runtime::backend::metal::{CausalAttentionF32Dispatch, MetalRuntime};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::tensor::Tensor;
use ironspark_runtime::Result;

use crate::loader::{
    LoadedMlxDenseTensor, QwenMlxFullAttentionLayerDenseWeights,
    QwenMlxFullAttentionLayerQ4Weights, QwenMlxMlpQ4Weights,
};

#[derive(Clone, Debug, PartialEq)]
pub struct QwenFullAttentionPrelude {
    pub batch_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub q: Vec<f32>,
    pub q_gate: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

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

pub fn qwen_full_attention_prelude_reference(
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
) -> Result<QwenFullAttentionPrelude> {
    let dims =
        infer_full_attention_dims(input, q4, dense, "qwen_full_attention_prelude_reference")?;
    let q_and_gate = q4
        .q_proj
        .matrix
        .linear_f32_reference(input, dims.batch_size, None)?;
    let (q, q_gate) = split_q_gate_reference(
        &q_and_gate,
        dims.batch_size,
        dims.num_attention_heads,
        dims.head_dim,
    )?;
    let q = qwen_rms_norm_reference(&q, &dense.q_norm_weight, 1.0e-6)?;
    let k = q4
        .k_proj
        .matrix
        .linear_f32_reference(input, dims.batch_size, None)?;
    let k = qwen_rms_norm_reference(&k, &dense.k_norm_weight, 1.0e-6)?;
    let v = q4
        .v_proj
        .matrix
        .linear_f32_reference(input, dims.batch_size, None)?;

    Ok(QwenFullAttentionPrelude {
        batch_size: dims.batch_size,
        num_attention_heads: dims.num_attention_heads,
        num_key_value_heads: dims.num_key_value_heads,
        head_dim: dims.head_dim,
        q,
        q_gate,
        k,
        v,
    })
}

pub fn qwen_full_attention_prelude_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
) -> Result<QwenFullAttentionPrelude> {
    let dims =
        infer_full_attention_dims(input, q4, dense, "qwen_full_attention_prelude_metal_fused")?;
    let input_tensor = runtime.tensor_from_f32_slice([dims.batch_size, dims.hidden_size], input)?;
    let q_weight = runtime.upload_q4_affine(&q4.q_proj.matrix)?;
    let k_weight = runtime.upload_q4_affine(&q4.k_proj.matrix)?;
    let v_weight = runtime.upload_q4_affine(&q4.v_proj.matrix)?;
    let q_and_gate = runtime.linear_q4_fused(&input_tensor, &q_weight, None)?;
    let (q_tensor, q_gate_tensor) =
        runtime.split_q_gate_f32(&q_and_gate, dims.num_attention_heads, dims.head_dim)?;
    let q_norm_weight =
        runtime.tensor_from_f32_slice([dims.head_dim], &dense.q_norm_weight.values)?;
    let k_norm_weight =
        runtime.tensor_from_f32_slice([dims.head_dim], &dense.k_norm_weight.values)?;
    let q_tensor = runtime.rms_norm_f32(&q_tensor, &q_norm_weight, 1.0e-6)?;
    let k_tensor = runtime
        .linear_q4_fused(&input_tensor, &k_weight, None)?
        .reshape([dims.batch_size * dims.num_key_value_heads, dims.head_dim])?;
    let k_tensor = runtime.rms_norm_f32(&k_tensor, &k_norm_weight, 1.0e-6)?;
    let v_tensor = runtime
        .linear_q4_fused(&input_tensor, &v_weight, None)?
        .reshape([dims.batch_size * dims.num_key_value_heads, dims.head_dim])?;

    Ok(QwenFullAttentionPrelude {
        batch_size: dims.batch_size,
        num_attention_heads: dims.num_attention_heads,
        num_key_value_heads: dims.num_key_value_heads,
        head_dim: dims.head_dim,
        q: q_tensor.read_f32()?,
        q_gate: q_gate_tensor.read_f32()?,
        k: k_tensor.read_f32()?,
        v: v_tensor.read_f32()?,
    })
}

pub fn qwen_full_attention_reference(
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    rotary_dim: usize,
    rope_theta: f32,
) -> Result<Vec<f32>> {
    let prelude = qwen_full_attention_prelude_reference(input, q4, dense)?;
    let context = qwen_full_attention_context_reference(&prelude, rotary_dim, rope_theta)?;
    qwen_full_attention_output_reference(&context, &prelude.q_gate, q4)
}

pub fn qwen_full_attention_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    rotary_dim: usize,
    rope_theta: f32,
) -> Result<Vec<f32>> {
    let prelude = qwen_full_attention_prelude_metal_fused(runtime, input, q4, dense)?;
    let context =
        qwen_full_attention_context_metal_fused(runtime, &prelude, rotary_dim, rope_theta)?;
    qwen_full_attention_output_metal_fused(runtime, &context, &prelude.q_gate, q4)
}

pub fn qwen_full_attention_context_reference(
    prelude: &QwenFullAttentionPrelude,
    rotary_dim: usize,
    rope_theta: f32,
) -> Result<Vec<f32>> {
    validate_full_attention_core_inputs(
        prelude,
        rotary_dim,
        rope_theta,
        "qwen_full_attention_context_reference",
    )?;
    let q = rope_mlx_nontraditional_reference(
        &prelude.q,
        prelude.batch_size,
        prelude.num_attention_heads,
        prelude.head_dim,
        rotary_dim,
        rope_theta,
    );
    let k = rope_mlx_nontraditional_reference(
        &prelude.k,
        prelude.batch_size,
        prelude.num_key_value_heads,
        prelude.head_dim,
        rotary_dim,
        rope_theta,
    );
    Ok(causal_attention_reference(
        &q,
        &k,
        &prelude.v,
        prelude.batch_size,
        prelude.num_attention_heads,
        prelude.num_key_value_heads,
        prelude.head_dim,
    ))
}

pub fn qwen_full_attention_context_metal_fused(
    runtime: &MetalRuntime,
    prelude: &QwenFullAttentionPrelude,
    rotary_dim: usize,
    rope_theta: f32,
) -> Result<Vec<f32>> {
    validate_full_attention_core_inputs(
        prelude,
        rotary_dim,
        rope_theta,
        "qwen_full_attention_context_metal_fused",
    )?;
    let q = runtime.tensor_from_f32_slice(
        [
            prelude.batch_size * prelude.num_attention_heads,
            prelude.head_dim,
        ],
        &prelude.q,
    )?;
    let k = runtime.tensor_from_f32_slice(
        [
            prelude.batch_size * prelude.num_key_value_heads,
            prelude.head_dim,
        ],
        &prelude.k,
    )?;
    let v = runtime.tensor_from_f32_slice(
        [
            prelude.batch_size * prelude.num_key_value_heads,
            prelude.head_dim,
        ],
        &prelude.v,
    )?;
    let q = runtime.rope_f32(
        &q,
        prelude.batch_size,
        prelude.num_attention_heads,
        prelude.head_dim,
        rotary_dim,
        rope_theta,
    )?;
    let k = runtime.rope_f32(
        &k,
        prelude.batch_size,
        prelude.num_key_value_heads,
        prelude.head_dim,
        rotary_dim,
        rope_theta,
    )?;
    let output = runtime.causal_attention_f32(
        &q,
        &k,
        &v,
        CausalAttentionF32Dispatch {
            seq_len: prelude.batch_size,
            num_heads: prelude.num_attention_heads,
            num_kv_heads: prelude.num_key_value_heads,
            head_dim: prelude.head_dim,
        },
    )?;
    output.read_f32()
}

pub fn qwen_full_attention_output_reference(
    attention_output: &[f32],
    q_gate: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
) -> Result<Vec<f32>> {
    let batch_size = validate_full_attention_output_inputs(
        attention_output,
        q_gate,
        q4,
        "qwen_full_attention_output_reference",
    )?;
    let gated = q_gate
        .iter()
        .zip(attention_output.iter())
        .map(|(gate, value)| sigmoid(*gate) * value)
        .collect::<Vec<_>>();
    q4.o_proj
        .matrix
        .linear_f32_reference(&gated, batch_size, None)
}

pub fn qwen_full_attention_output_metal_fused(
    runtime: &MetalRuntime,
    attention_output: &[f32],
    q_gate: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
) -> Result<Vec<f32>> {
    let batch_size = validate_full_attention_output_inputs(
        attention_output,
        q_gate,
        q4,
        "qwen_full_attention_output_metal_fused",
    )?;
    let input_features = q4.o_proj.matrix.in_features();
    let attention_tensor =
        runtime.tensor_from_f32_slice([batch_size, input_features], attention_output)?;
    let gate_tensor = runtime.tensor_from_f32_slice([batch_size, input_features], q_gate)?;
    let gated = runtime.sigmoid_mul_f32(&gate_tensor, &attention_tensor)?;
    let output_weight = runtime.upload_q4_affine(&q4.o_proj.matrix)?;
    let output = runtime.linear_q4_fused(&gated, &output_weight, None)?;
    output.read_f32()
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FullAttentionDims {
    batch_size: usize,
    hidden_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
}

fn infer_full_attention_dims(
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    op: &str,
) -> Result<FullAttentionDims> {
    let hidden_size = q4.q_proj.matrix.in_features();
    let head_dim = expect_rank1_dense_len(&dense.q_norm_weight, op, "q_norm")?;
    let k_head_dim = expect_rank1_dense_len(&dense.k_norm_weight, op, "k_norm")?;
    if head_dim != k_head_dim {
        return Err(RuntimeError::new(format!(
            "{op} q_norm head_dim {head_dim} does not match k_norm head_dim {k_head_dim}"
        ))
        .into());
    }
    let batch_size = validate_batched_input(input, hidden_size, op)?;
    if q4.k_proj.matrix.in_features() != hidden_size
        || q4.v_proj.matrix.in_features() != hidden_size
    {
        return Err(RuntimeError::new(format!(
            "{op} q/k/v projection input features must all match hidden size {hidden_size}"
        ))
        .into());
    }
    let q_features = q4.q_proj.matrix.out_features();
    let q_block = head_dim
        .checked_mul(2)
        .ok_or_else(|| RuntimeError::new(format!("{op} q head block overflow")))?;
    if !q_features.is_multiple_of(q_block) {
        return Err(RuntimeError::new(format!(
            "{op} q_proj out_features {q_features} is not divisible by 2 * head_dim {head_dim}"
        ))
        .into());
    }
    let num_attention_heads = q_features / q_block;
    let k_features = q4.k_proj.matrix.out_features();
    let v_features = q4.v_proj.matrix.out_features();
    if k_features != v_features {
        return Err(RuntimeError::new(format!(
            "{op} k_proj out_features {k_features} does not match v_proj out_features {v_features}"
        ))
        .into());
    }
    if !k_features.is_multiple_of(head_dim) {
        return Err(RuntimeError::new(format!(
            "{op} k_proj out_features {k_features} is not divisible by head_dim {head_dim}"
        ))
        .into());
    }
    let num_key_value_heads = k_features / head_dim;
    let attention_output_features = num_attention_heads
        .checked_mul(head_dim)
        .ok_or_else(|| RuntimeError::new(format!("{op} attention output feature overflow")))?;
    if q4.o_proj.matrix.in_features() != attention_output_features {
        return Err(RuntimeError::new(format!(
            "{op} o_proj in_features {} does not match attention output features {attention_output_features}",
            q4.o_proj.matrix.in_features()
        ))
        .into());
    }
    Ok(FullAttentionDims {
        batch_size,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
    })
}

fn split_q_gate_reference(
    q_and_gate: &[f32],
    batch_size: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let output_count = batch_size
        .checked_mul(num_heads)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| RuntimeError::new("split_q_gate_reference output count overflow"))?;
    let expected_input_count = output_count
        .checked_mul(2)
        .ok_or_else(|| RuntimeError::new("split_q_gate_reference input count overflow"))?;
    if q_and_gate.len() != expected_input_count {
        return Err(RuntimeError::new(format!(
            "split_q_gate_reference input count {} does not match expected {expected_input_count}",
            q_and_gate.len()
        ))
        .into());
    }
    let mut q = vec![0.0_f32; output_count];
    let mut gate = vec![0.0_f32; output_count];
    for batch in 0..batch_size {
        for head in 0..num_heads {
            let input_base = batch * (num_heads * 2 * head_dim) + head * (2 * head_dim);
            let output_base = batch * (num_heads * head_dim) + head * head_dim;
            q[output_base..output_base + head_dim]
                .copy_from_slice(&q_and_gate[input_base..input_base + head_dim]);
            gate[output_base..output_base + head_dim]
                .copy_from_slice(&q_and_gate[input_base + head_dim..input_base + 2 * head_dim]);
        }
    }
    Ok((q, gate))
}

fn validate_full_attention_core_inputs(
    prelude: &QwenFullAttentionPrelude,
    rotary_dim: usize,
    rope_theta: f32,
    op: &str,
) -> Result<()> {
    if prelude.batch_size == 0
        || prelude.num_attention_heads == 0
        || prelude.num_key_value_heads == 0
        || prelude.head_dim == 0
    {
        return Err(RuntimeError::new(format!(
            "{op} batch_size, num_attention_heads, num_key_value_heads, and head_dim must be > 0"
        ))
        .into());
    }
    if !prelude
        .num_attention_heads
        .is_multiple_of(prelude.num_key_value_heads)
    {
        return Err(RuntimeError::new(format!(
            "{op} num_attention_heads {} must be divisible by num_key_value_heads {}",
            prelude.num_attention_heads, prelude.num_key_value_heads
        ))
        .into());
    }
    validate_rotary_config(rotary_dim, prelude.head_dim, rope_theta, op)?;
    let q_count = prelude
        .batch_size
        .checked_mul(prelude.num_attention_heads)
        .and_then(|value| value.checked_mul(prelude.head_dim))
        .ok_or_else(|| RuntimeError::new(format!("{op} q count overflow")))?;
    let kv_count = prelude
        .batch_size
        .checked_mul(prelude.num_key_value_heads)
        .and_then(|value| value.checked_mul(prelude.head_dim))
        .ok_or_else(|| RuntimeError::new(format!("{op} kv count overflow")))?;
    if prelude.q.len() != q_count {
        return Err(RuntimeError::new(format!(
            "{op} q count {} does not match expected {q_count}",
            prelude.q.len()
        ))
        .into());
    }
    if prelude.q_gate.len() != q_count {
        return Err(RuntimeError::new(format!(
            "{op} q_gate count {} does not match expected {q_count}",
            prelude.q_gate.len()
        ))
        .into());
    }
    if prelude.k.len() != kv_count {
        return Err(RuntimeError::new(format!(
            "{op} k count {} does not match expected {kv_count}",
            prelude.k.len()
        ))
        .into());
    }
    if prelude.v.len() != kv_count {
        return Err(RuntimeError::new(format!(
            "{op} v count {} does not match expected {kv_count}",
            prelude.v.len()
        ))
        .into());
    }
    Ok(())
}

fn validate_rotary_config(
    rotary_dim: usize,
    head_dim: usize,
    rope_theta: f32,
    op: &str,
) -> Result<()> {
    if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
        return Err(RuntimeError::new(format!(
            "{op} rotary_dim {rotary_dim} must be even and in 1..={head_dim}"
        ))
        .into());
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(RuntimeError::new(format!(
            "{op} rope_theta {rope_theta} must be finite and > 0"
        ))
        .into());
    }
    Ok(())
}

fn rope_mlx_nontraditional_reference(
    input: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
) -> Vec<f32> {
    let mut output = input.to_vec();
    let half_rotary = rotary_dim / 2;
    for token in 0..seq_len {
        for head in 0..num_heads {
            let base = (token * num_heads + head) * head_dim;
            for pair in 0..half_rotary {
                let inv_freq = theta.powf(-(pair as f32) / half_rotary as f32);
                let angle = token as f32 * inv_freq;
                let cos = angle.cos();
                let sin = angle.sin();
                let x1_index = base + pair;
                let x2_index = base + half_rotary + pair;
                let x1 = input[x1_index];
                let x2 = input[x2_index];
                output[x1_index] = x1 * cos - x2 * sin;
                output[x2_index] = x1 * sin + x2 * cos;
            }
        }
    }
    output
}

fn causal_attention_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0_f32; q.len()];
    let scale = (head_dim as f32).sqrt().recip();
    for query_pos in 0..seq_len {
        for head in 0..num_heads {
            let kv_head = head * num_kv_heads / num_heads;
            let q_base = (query_pos * num_heads + head) * head_dim;
            let mut max_score = f32::NEG_INFINITY;
            for key_pos in 0..=query_pos {
                let k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
                let mut score = 0.0_f32;
                for dim in 0..head_dim {
                    score += q[q_base + dim] * k[k_base + dim];
                }
                max_score = max_score.max(score * scale);
            }
            let mut denominator = 0.0_f32;
            for key_pos in 0..=query_pos {
                let k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
                let mut score = 0.0_f32;
                for dim in 0..head_dim {
                    score += q[q_base + dim] * k[k_base + dim];
                }
                denominator += ((score * scale) - max_score).exp();
            }
            for dim in 0..head_dim {
                let mut weighted_sum = 0.0_f32;
                for key_pos in 0..=query_pos {
                    let k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
                    let v_base = (key_pos * num_kv_heads + kv_head) * head_dim;
                    let mut score = 0.0_f32;
                    for score_dim in 0..head_dim {
                        score += q[q_base + score_dim] * k[k_base + score_dim];
                    }
                    let weight = ((score * scale) - max_score).exp() / denominator;
                    weighted_sum += weight * v[v_base + dim];
                }
                output[q_base + dim] = weighted_sum;
            }
        }
    }
    output
}

fn validate_full_attention_output_inputs(
    attention_output: &[f32],
    q_gate: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    op: &str,
) -> Result<usize> {
    if attention_output.len() != q_gate.len() {
        return Err(RuntimeError::new(format!(
            "{op} attention output count {} does not match q_gate count {}",
            attention_output.len(),
            q_gate.len()
        ))
        .into());
    }
    let input_features = q4.o_proj.matrix.in_features();
    validate_batched_input(attention_output, input_features, op)
}

fn expect_rank1_dense_len(tensor: &LoadedMlxDenseTensor, op: &str, name: &str) -> Result<usize> {
    if tensor.metadata.shape.len() != 1 {
        return Err(RuntimeError::new(format!(
            "{op} {name} weight shape {:?} must be rank 1",
            tensor.metadata.shape
        ))
        .into());
    }
    let len = tensor.metadata.shape[0];
    if len == 0 {
        return Err(RuntimeError::new(format!("{op} {name} weight length must be > 0")).into());
    }
    if tensor.values.len() != len {
        return Err(RuntimeError::new(format!(
            "{op} {name} weight count {} does not match shape length {len}",
            tensor.values.len()
        ))
        .into());
    }
    Ok(len)
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}
