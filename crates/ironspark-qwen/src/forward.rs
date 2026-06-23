//! Qwen reference forward helpers.

use ironspark_runtime::backend::metal::{
    CausalAttentionF32Dispatch, DecodeAttentionF32Dispatch, GatedDeltaF32Dispatch,
    GatedDeltaF32Inputs, GatedDeltaStepF32Dispatch, GatedDeltaStepF32Inputs, MetalRuntime,
    RmsNormF32Input, RopeF32Dispatch,
};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::tensor::Tensor;
use ironspark_runtime::Result;

use crate::config::QwenTextConfig;
use crate::kv_cache::{
    QwenFullAttentionKvCache, QwenFullAttentionMetalKvCache, QwenLinearAttentionCache,
    QwenLinearAttentionMetalCache,
};
use crate::loader::{
    LoadedMlxDenseTensor, QwenMlxFullAttentionLayerDenseWeights,
    QwenMlxFullAttentionLayerQ4Weights, QwenMlxLinearAttentionLayerDenseWeights,
    QwenMlxLinearAttentionLayerQ4Weights, QwenMlxMlpQ4Weights,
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

#[derive(Debug)]
struct QwenFullAttentionPreludeTensors<'rt> {
    batch_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    q: Tensor<'rt>,
    q_gate: Tensor<'rt>,
    k: Tensor<'rt>,
    v: Tensor<'rt>,
}

struct LinearAttentionDecodeStep<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    a: &'a [f32],
    b: &'a [f32],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenFullAttentionConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_epsilon: f32,
}

impl QwenFullAttentionConfig {
    pub fn from_text_config(config: &QwenTextConfig) -> Result<Self> {
        if config.hidden_size == 0
            || config.num_attention_heads == 0
            || config.num_key_value_heads == 0
            || config.head_dim == 0
        {
            return Err(
                RuntimeError::new("Qwen full attention config dimensions must be > 0").into(),
            );
        }
        config
            .num_attention_heads
            .checked_mul(config.head_dim)
            .ok_or_else(|| RuntimeError::new("Qwen full attention feature count overflow"))?;
        if !config
            .num_attention_heads
            .is_multiple_of(config.num_key_value_heads)
        {
            return Err(RuntimeError::new(format!(
                "Qwen num_attention_heads {} must be divisible by num_key_value_heads {}",
                config.num_attention_heads, config.num_key_value_heads
            ))
            .into());
        }
        if !config.partial_rotary_factor.is_finite() || config.partial_rotary_factor <= 0.0 {
            return Err(RuntimeError::new(format!(
                "Qwen partial_rotary_factor {} must be finite and > 0",
                config.partial_rotary_factor
            ))
            .into());
        }
        let rotary_dim_f32 = config.head_dim as f32 * config.partial_rotary_factor;
        let rotary_dim = rotary_dim_f32.round() as usize;
        if (rotary_dim_f32 - rotary_dim as f32).abs() > 1.0e-5 {
            return Err(RuntimeError::new(format!(
                "Qwen rotary_dim {rotary_dim_f32} derived from head_dim {} and partial_rotary_factor {} must be an integer",
                config.head_dim, config.partial_rotary_factor
            ))
            .into());
        }
        validate_rotary_config(
            rotary_dim,
            config.head_dim,
            config.rope_theta,
            "Qwen full attention config",
        )?;
        if !config.rms_norm_eps.is_finite() || config.rms_norm_eps <= 0.0 {
            return Err(RuntimeError::new(format!(
                "Qwen rms_norm_eps {} must be finite and > 0",
                config.rms_norm_eps
            ))
            .into());
        }
        Ok(Self {
            hidden_size: config.hidden_size,
            num_attention_heads: config.num_attention_heads,
            num_key_value_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            rotary_dim,
            rope_theta: config.rope_theta,
            rms_norm_epsilon: config.rms_norm_eps,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLinearAttentionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub key_value_features: usize,
    pub value_features: usize,
    pub qkv_features: usize,
    pub gate_features: usize,
    pub conv_kernel_dim: usize,
    pub linear_norm_features: usize,
    pub rms_norm_epsilon: f32,
}

impl QwenLinearAttentionConfig {
    pub fn from_text_config(config: &QwenTextConfig) -> Result<Self> {
        if config.hidden_size == 0
            || config.intermediate_size == 0
            || config.linear_key_head_dim == 0
            || config.linear_value_head_dim == 0
            || config.linear_num_key_heads == 0
            || config.linear_num_value_heads == 0
            || config.linear_conv_kernel_dim == 0
        {
            return Err(
                RuntimeError::new("Qwen linear attention config dimensions must be > 0").into(),
            );
        }
        if !config.rms_norm_eps.is_finite() || config.rms_norm_eps <= 0.0 {
            return Err(RuntimeError::new(format!(
                "Qwen rms_norm_eps {} must be finite and > 0",
                config.rms_norm_eps
            ))
            .into());
        }
        let key_value_features = config
            .linear_num_key_heads
            .checked_mul(config.linear_key_head_dim)
            .ok_or_else(|| {
                RuntimeError::new("Qwen linear attention key/value feature count overflow")
            })?;
        let value_features = config
            .linear_num_value_heads
            .checked_mul(config.linear_value_head_dim)
            .ok_or_else(|| {
                RuntimeError::new("Qwen linear attention value feature count overflow")
            })?;
        let qkv_features = key_value_features
            .checked_mul(2)
            .and_then(|features| features.checked_add(value_features))
            .ok_or_else(|| RuntimeError::new("Qwen linear attention qkv feature count overflow"))?;
        if !config
            .linear_num_value_heads
            .is_multiple_of(config.linear_num_key_heads)
        {
            return Err(RuntimeError::new(format!(
                "Qwen linear_num_value_heads {} must be divisible by linear_num_key_heads {}",
                config.linear_num_value_heads, config.linear_num_key_heads
            ))
            .into());
        }

        Ok(Self {
            hidden_size: config.hidden_size,
            intermediate_size: config.intermediate_size,
            num_key_heads: config.linear_num_key_heads,
            num_value_heads: config.linear_num_value_heads,
            key_head_dim: config.linear_key_head_dim,
            value_head_dim: config.linear_value_head_dim,
            key_value_features,
            value_features,
            qkv_features,
            gate_features: config.linear_num_value_heads,
            conv_kernel_dim: config.linear_conv_kernel_dim,
            linear_norm_features: config.linear_value_head_dim,
            rms_norm_epsilon: config.rms_norm_eps,
        })
    }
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
    qwen_full_attention_prelude_reference_impl(
        input,
        q4,
        dense,
        None,
        "qwen_full_attention_prelude_reference",
    )
}

fn qwen_full_attention_prelude_reference_with_config(
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: &QwenFullAttentionConfig,
) -> Result<QwenFullAttentionPrelude> {
    qwen_full_attention_prelude_reference_impl(
        input,
        q4,
        dense,
        Some(config),
        "qwen_full_attention_prelude_reference",
    )
}

fn qwen_full_attention_prelude_reference_impl(
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: Option<&QwenFullAttentionConfig>,
    op: &str,
) -> Result<QwenFullAttentionPrelude> {
    let dims = infer_full_attention_dims(input, q4, dense, op)?;
    let epsilon = if let Some(config) = config {
        validate_full_attention_config_matches_dims(config, dims, op)?;
        config.rms_norm_epsilon
    } else {
        1.0e-6
    };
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
    let q = qwen_rms_norm_reference(&q, &dense.q_norm_weight, epsilon)?;
    let k = q4
        .k_proj
        .matrix
        .linear_f32_reference(input, dims.batch_size, None)?;
    let k = qwen_rms_norm_reference(&k, &dense.k_norm_weight, epsilon)?;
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
    qwen_full_attention_prelude_metal_fused_impl(
        runtime,
        input,
        q4,
        dense,
        None,
        "qwen_full_attention_prelude_metal_fused",
    )
}

fn qwen_full_attention_prelude_metal_fused_impl(
    runtime: &MetalRuntime,
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: Option<&QwenFullAttentionConfig>,
    op: &str,
) -> Result<QwenFullAttentionPrelude> {
    let dims = infer_full_attention_dims(input, q4, dense, op)?;
    let input_tensor = runtime.tensor_from_f32_slice([dims.batch_size, dims.hidden_size], input)?;
    let prelude = qwen_full_attention_prelude_metal_fused_tensors_impl(
        runtime,
        &input_tensor,
        q4,
        dense,
        config,
        op,
    )?;

    Ok(QwenFullAttentionPrelude {
        batch_size: prelude.batch_size,
        num_attention_heads: prelude.num_attention_heads,
        num_key_value_heads: prelude.num_key_value_heads,
        head_dim: prelude.head_dim,
        q: prelude.q.read_f32()?,
        q_gate: prelude.q_gate.read_f32()?,
        k: prelude.k.read_f32()?,
        v: prelude.v.read_f32()?,
    })
}

fn qwen_full_attention_prelude_metal_fused_tensors_impl<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: Option<&QwenFullAttentionConfig>,
    op: &str,
) -> Result<QwenFullAttentionPreludeTensors<'rt>> {
    let dims = infer_full_attention_tensor_dims(input, q4, dense, op)?;
    let epsilon = if let Some(config) = config {
        validate_full_attention_config_matches_dims(config, dims, op)?;
        config.rms_norm_epsilon
    } else {
        1.0e-6
    };
    let q_weight = runtime.upload_q4_affine(&q4.q_proj.matrix)?;
    let k_weight = runtime.upload_q4_affine(&q4.k_proj.matrix)?;
    let v_weight = runtime.upload_q4_affine(&q4.v_proj.matrix)?;
    let mut projections =
        runtime.linear_q4_fused_batch(input, &[&q_weight, &k_weight, &v_weight])?;
    let v_tensor = pop_full_attention_projection(&mut projections, "v_proj")?
        .reshape([dims.batch_size * dims.num_key_value_heads, dims.head_dim])?;
    let k_tensor = pop_full_attention_projection(&mut projections, "k_proj")?
        .reshape([dims.batch_size * dims.num_key_value_heads, dims.head_dim])?;
    let q_and_gate = pop_full_attention_projection(&mut projections, "q_proj")?;
    let (q_tensor, q_gate_tensor) =
        runtime.split_q_gate_f32(&q_and_gate, dims.num_attention_heads, dims.head_dim)?;
    let q_norm_weight =
        runtime.tensor_from_f32_slice([dims.head_dim], &dense.q_norm_weight.values)?;
    let k_norm_weight =
        runtime.tensor_from_f32_slice([dims.head_dim], &dense.k_norm_weight.values)?;
    let mut normalized = runtime.rms_norm_f32_batch(&[
        RmsNormF32Input {
            input: &q_tensor,
            weight: &q_norm_weight,
            epsilon,
        },
        RmsNormF32Input {
            input: &k_tensor,
            weight: &k_norm_weight,
            epsilon,
        },
    ])?;
    let k_tensor = pop_full_attention_projection(&mut normalized, "k_norm")?;
    let q_tensor = pop_full_attention_projection(&mut normalized, "q_norm")?;

    Ok(QwenFullAttentionPreludeTensors {
        batch_size: dims.batch_size,
        num_attention_heads: dims.num_attention_heads,
        num_key_value_heads: dims.num_key_value_heads,
        head_dim: dims.head_dim,
        q: q_tensor,
        q_gate: q_gate_tensor,
        k: k_tensor,
        v: v_tensor,
    })
}

fn pop_full_attention_projection<'rt>(
    outputs: &mut Vec<Tensor<'rt>>,
    name: &str,
) -> Result<Tensor<'rt>> {
    outputs
        .pop()
        .ok_or_else(|| RuntimeError::new(format!("missing {name} output")).into())
}

pub fn qwen_full_attention_reference(
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: &QwenFullAttentionConfig,
) -> Result<Vec<f32>> {
    let prelude = qwen_full_attention_prelude_reference_with_config(input, q4, dense, config)?;
    let context =
        qwen_full_attention_context_reference(&prelude, config.rotary_dim, config.rope_theta)?;
    qwen_full_attention_output_reference(&context, &prelude.q_gate, q4)
}

pub fn qwen_linear_attention_reference(
    input: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
) -> Result<Vec<f32>> {
    let dims =
        infer_linear_attention_dims(input, q4, dense, config, "qwen_linear_attention_reference")?;

    let qkv = q4
        .in_proj_qkv
        .matrix
        .linear_f32_reference(input, dims.seq_len, None)?;
    let z = q4
        .in_proj_z
        .matrix
        .linear_f32_reference(input, dims.seq_len, None)?;
    let a = q4
        .in_proj_a
        .matrix
        .linear_f32_reference(input, dims.seq_len, None)?;
    let b = q4
        .in_proj_b
        .matrix
        .linear_f32_reference(input, dims.seq_len, None)?;

    let conv_out = linear_attention_depthwise_conv1d_silu_reference(
        &qkv,
        dense,
        dims.seq_len,
        dims.qkv_features,
        dims.conv_kernel_dim,
    )?;
    let (q, k, v) = linear_attention_split_qkv(&conv_out, dims);
    let q = linear_attention_qk_rms_norm_scale(
        &q,
        dims.seq_len,
        dims.num_key_heads,
        dims.key_head_dim,
        true,
    );
    let k = linear_attention_qk_rms_norm_scale(
        &k,
        dims.seq_len,
        dims.num_key_heads,
        dims.key_head_dim,
        false,
    );
    let y = gated_delta_reference(&q, &k, &v, &a, &b, dense, dims)?;
    let normed = linear_attention_rms_norm_gated_reference(&y, &z, dense, config, dims)?;
    q4.out_proj
        .matrix
        .linear_f32_reference(&normed, dims.seq_len, None)
}

pub fn qwen_linear_attention_qkv_conv_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
) -> Result<Vec<f32>> {
    let dims = infer_linear_attention_dims(
        input,
        q4,
        dense,
        config,
        "qwen_linear_attention_qkv_conv_metal_fused",
    )?;
    let input_tensor = runtime.tensor_from_f32_slice([dims.seq_len, dims.hidden_size], input)?;
    let qkv_weight = runtime.upload_q4_affine(&q4.in_proj_qkv.matrix)?;
    let qkv = runtime.linear_q4_fused(&input_tensor, &qkv_weight, None)?;
    let conv_weight = runtime.tensor_from_f32_slice(
        [dims.qkv_features, dims.conv_kernel_dim, 1],
        &dense.conv1d_weight.values,
    )?;
    let conv_out = runtime.depthwise_causal_conv1d_silu_f32(&qkv, &conv_weight)?;
    conv_out.read_f32()
}

pub fn qwen_linear_attention_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
) -> Result<Vec<f32>> {
    let dims = infer_linear_attention_dims(
        input,
        q4,
        dense,
        config,
        "qwen_linear_attention_metal_fused",
    )?;
    let input_tensor = runtime.tensor_from_f32_slice([dims.seq_len, dims.hidden_size], input)?;
    let output = qwen_linear_attention_metal_fused_tensor_with_dims(
        runtime,
        &input_tensor,
        q4,
        dense,
        config,
        dims,
    )?;
    output.read_f32()
}

fn qwen_linear_attention_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
) -> Result<Tensor<'rt>> {
    let input_dims = input.shape().dims();
    if input_dims.len() != 2 {
        return Err(RuntimeError::new(format!(
            "qwen_linear_attention_metal_fused_tensor input must have rank 2, got shape {input_dims:?}"
        ))
        .into());
    }
    let dims = infer_linear_attention_dims_for_seq_len(
        input_dims[0],
        q4,
        dense,
        config,
        "qwen_linear_attention_metal_fused_tensor",
    )?;
    if input_dims != [dims.seq_len, dims.hidden_size] {
        return Err(RuntimeError::new(format!(
            "qwen_linear_attention_metal_fused_tensor input shape {input_dims:?} does not match expected [{}, {}]",
            dims.seq_len, dims.hidden_size
        ))
        .into());
    }
    qwen_linear_attention_metal_fused_tensor_with_dims(runtime, input, q4, dense, config, dims)
}

fn qwen_linear_attention_metal_fused_tensor_with_dims<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
    dims: LinearAttentionDims,
) -> Result<Tensor<'rt>> {
    if input.shape().dims() != [dims.seq_len, dims.hidden_size] {
        return Err(RuntimeError::new(format!(
            "qwen_linear_attention_metal_fused_tensor input shape {:?} does not match expected [{}, {}]",
            input.shape().dims(),
            dims.seq_len,
            dims.hidden_size
        ))
        .into());
    }

    let qkv_weight = runtime.upload_q4_affine(&q4.in_proj_qkv.matrix)?;
    let z_weight = runtime.upload_q4_affine(&q4.in_proj_z.matrix)?;
    let a_weight = runtime.upload_q4_affine(&q4.in_proj_a.matrix)?;
    let b_weight = runtime.upload_q4_affine(&q4.in_proj_b.matrix)?;
    let out_weight = runtime.upload_q4_affine(&q4.out_proj.matrix)?;

    let qkv = runtime.linear_q4_fused(input, &qkv_weight, None)?;
    let z = runtime.linear_q4_fused(input, &z_weight, None)?;
    let a = runtime.linear_q4_fused(input, &a_weight, None)?;
    let b = runtime.linear_q4_fused(input, &b_weight, None)?;

    let conv_weight = runtime.tensor_from_f32_slice(
        [dims.qkv_features, dims.conv_kernel_dim, 1],
        &dense.conv1d_weight.values,
    )?;
    let conv_out = runtime.depthwise_causal_conv1d_silu_f32(&qkv, &conv_weight)?;
    let (q, k, v) = runtime.split_qkv_f32(
        &conv_out,
        dims.num_key_heads,
        dims.num_value_heads,
        dims.key_head_dim,
        dims.value_head_dim,
    )?;

    let inv_scale = (dims.key_head_dim as f32).sqrt().recip();
    let q_norm_weight = runtime.tensor_from_f32_slice(
        [dims.key_head_dim],
        &vec![inv_scale * inv_scale; dims.key_head_dim],
    )?;
    let k_norm_weight =
        runtime.tensor_from_f32_slice([dims.key_head_dim], &vec![inv_scale; dims.key_head_dim])?;
    let q = runtime.rms_norm_f32(&q, &q_norm_weight, 1.0e-6)?;
    let k = runtime.rms_norm_f32(&k, &k_norm_weight, 1.0e-6)?;

    let a_log = runtime.tensor_from_f32_slice([dims.num_value_heads], &dense.a_log.values)?;
    let dt_bias = runtime.tensor_from_f32_slice([dims.num_value_heads], &dense.dt_bias.values)?;
    let y = runtime.gated_delta_f32(
        GatedDeltaF32Inputs {
            q: &q,
            k: &k,
            v: &v,
            a: &a,
            b: &b,
            a_log: &a_log,
            dt_bias: &dt_bias,
        },
        GatedDeltaF32Dispatch {
            seq_len: dims.seq_len,
            num_key_heads: dims.num_key_heads,
            num_value_heads: dims.num_value_heads,
            key_head_dim: dims.key_head_dim,
            value_head_dim: dims.value_head_dim,
        },
    )?;

    let norm_weight = runtime
        .tensor_from_f32_slice([dims.value_head_dim], &dense.linear_attn_norm_weight.values)?;
    let normed = runtime.rms_norm_f32(&y, &norm_weight, config.rms_norm_epsilon)?;
    let z = z.reshape([dims.seq_len * dims.num_value_heads, dims.value_head_dim])?;
    let gated = runtime.silu_mul_f32(&z, &normed)?;
    let gated = gated.reshape([dims.seq_len, dims.value_features])?;
    runtime.linear_q4_fused(&gated, &out_weight, None)
}

pub fn qwen_linear_attention_decode_reference(
    input_token: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
    cache: &mut QwenLinearAttentionCache,
) -> Result<Vec<f32>> {
    let dims = infer_linear_attention_dims(
        input_token,
        q4,
        dense,
        config,
        "qwen_linear_attention_decode_reference",
    )?;
    if dims.seq_len != 1 {
        return Err(RuntimeError::new(format!(
            "qwen_linear_attention_decode_reference expected one token, got seq_len {}",
            dims.seq_len
        ))
        .into());
    }

    let qkv = q4
        .in_proj_qkv
        .matrix
        .linear_f32_reference(input_token, 1, None)?;
    let z = q4
        .in_proj_z
        .matrix
        .linear_f32_reference(input_token, 1, None)?;
    let a = q4
        .in_proj_a
        .matrix
        .linear_f32_reference(input_token, 1, None)?;
    let b = q4
        .in_proj_b
        .matrix
        .linear_f32_reference(input_token, 1, None)?;

    let conv_out = linear_attention_decode_conv1d_silu_reference(
        &qkv,
        dense,
        dims,
        cache.conv_history(),
        cache.history_len(),
    )?;
    cache.append_qkv_to_history(&qkv)?;
    let (q, k, v) = linear_attention_split_qkv(&conv_out, dims);
    let q = linear_attention_qk_rms_norm_scale(&q, 1, dims.num_key_heads, dims.key_head_dim, true);
    let k = linear_attention_qk_rms_norm_scale(&k, 1, dims.num_key_heads, dims.key_head_dim, false);
    let y = gated_delta_decode_reference(
        LinearAttentionDecodeStep {
            q: &q,
            k: &k,
            v: &v,
            a: &a,
            b: &b,
        },
        dense,
        dims,
        cache,
    )?;
    cache.mark_decoded();
    let normed = linear_attention_rms_norm_gated_reference(&y, &z, dense, config, dims)?;
    q4.out_proj.matrix.linear_f32_reference(&normed, 1, None)
}

pub fn qwen_linear_attention_decode_metal_cached<'rt>(
    runtime: &'rt MetalRuntime,
    input_token: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
    cache: &mut QwenLinearAttentionMetalCache<'rt>,
) -> Result<Vec<f32>> {
    let dims = infer_linear_attention_dims(
        input_token,
        q4,
        dense,
        config,
        "qwen_linear_attention_decode_metal_cached",
    )?;
    if dims.seq_len != 1 {
        return Err(RuntimeError::new(format!(
            "qwen_linear_attention_decode_metal_cached expected one token, got seq_len {}",
            dims.seq_len
        ))
        .into());
    }

    let input = runtime.tensor_from_f32_slice([1, dims.hidden_size], input_token)?;
    let output = qwen_linear_attention_decode_metal_cached_tensor_with_dims(
        runtime, &input, q4, dense, config, cache, dims,
    )?;
    output.read_f32()
}

fn qwen_linear_attention_decode_metal_cached_tensor_with_dims<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
    cache: &mut QwenLinearAttentionMetalCache<'rt>,
    dims: LinearAttentionDims,
) -> Result<Tensor<'rt>> {
    if input.shape().dims() != [1, dims.hidden_size] {
        return Err(RuntimeError::new(format!(
            "qwen_linear_attention_decode_metal_cached input shape {:?} does not match expected [1, {}]",
            input.shape().dims(),
            dims.hidden_size
        ))
        .into());
    }
    let qkv_weight = runtime.upload_q4_affine(&q4.in_proj_qkv.matrix)?;
    let z_weight = runtime.upload_q4_affine(&q4.in_proj_z.matrix)?;
    let a_weight = runtime.upload_q4_affine(&q4.in_proj_a.matrix)?;
    let b_weight = runtime.upload_q4_affine(&q4.in_proj_b.matrix)?;
    let out_weight = runtime.upload_q4_affine(&q4.out_proj.matrix)?;

    let qkv = runtime.linear_q4_fused(input, &qkv_weight, None)?;
    let z = runtime.linear_q4_fused(input, &z_weight, None)?;
    let a = runtime.linear_q4_fused(input, &a_weight, None)?;
    let b = runtime.linear_q4_fused(input, &b_weight, None)?;

    let conv_weight = runtime.tensor_from_f32_slice(
        [dims.qkv_features, dims.conv_kernel_dim, 1],
        &dense.conv1d_weight.values,
    )?;
    let conv_out = runtime.linear_attention_decode_conv1d_silu_f32(
        &qkv,
        cache.conv_history(),
        &conv_weight,
        cache.history_len(),
    )?;
    let (q, k, v) = runtime.split_qkv_f32(
        &conv_out,
        dims.num_key_heads,
        dims.num_value_heads,
        dims.key_head_dim,
        dims.value_head_dim,
    )?;

    let inv_scale = (dims.key_head_dim as f32).sqrt().recip();
    let q_norm_weight = runtime.tensor_from_f32_slice(
        [dims.key_head_dim],
        &vec![inv_scale * inv_scale; dims.key_head_dim],
    )?;
    let k_norm_weight =
        runtime.tensor_from_f32_slice([dims.key_head_dim], &vec![inv_scale; dims.key_head_dim])?;
    let q = runtime.rms_norm_f32(&q, &q_norm_weight, 1.0e-6)?;
    let k = runtime.rms_norm_f32(&k, &k_norm_weight, 1.0e-6)?;

    let a_log = runtime.tensor_from_f32_slice([dims.num_value_heads], &dense.a_log.values)?;
    let dt_bias = runtime.tensor_from_f32_slice([dims.num_value_heads], &dense.dt_bias.values)?;
    let y = runtime.gated_delta_step_f32(
        GatedDeltaStepF32Inputs {
            q: &q,
            k: &k,
            v: &v,
            a: &a,
            b: &b,
            a_log: &a_log,
            dt_bias: &dt_bias,
            state: cache.recurrent_state(),
        },
        GatedDeltaStepF32Dispatch {
            num_key_heads: dims.num_key_heads,
            num_value_heads: dims.num_value_heads,
            key_head_dim: dims.key_head_dim,
            value_head_dim: dims.value_head_dim,
        },
    )?;

    let norm_weight = runtime
        .tensor_from_f32_slice([dims.value_head_dim], &dense.linear_attn_norm_weight.values)?;
    let normed = runtime.rms_norm_f32(&y, &norm_weight, config.rms_norm_epsilon)?;
    let z = z.reshape([dims.num_value_heads, dims.value_head_dim])?;
    let gated = runtime.silu_mul_f32(&z, &normed)?;
    let gated = gated.reshape([1, dims.value_features])?;
    let output = runtime.linear_q4_fused(&gated, &out_weight, None)?;
    cache.mark_decoded();
    Ok(output)
}

pub fn qwen_linear_attention_residual_reference(
    input: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
) -> Result<Vec<f32>> {
    let normed = qwen_rms_norm_reference(
        input,
        &dense.input_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let attention = qwen_linear_attention_reference(&normed, q4, dense, config)?;
    add_residual(
        input,
        &attention,
        "qwen_linear_attention_residual_reference",
    )
}

pub fn qwen_linear_attention_residual_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
) -> Result<Vec<f32>> {
    let batch_size = validate_batched_input(
        input,
        config.hidden_size,
        "qwen_linear_attention_residual_metal_fused",
    )?;
    let input_tensor = runtime.tensor_from_f32_slice([batch_size, config.hidden_size], input)?;
    let norm_weight = runtime
        .tensor_from_f32_slice([config.hidden_size], &dense.input_layernorm_weight.values)?;
    let normed = runtime.rms_norm_f32(&input_tensor, &norm_weight, config.rms_norm_epsilon)?;
    let attention = qwen_linear_attention_metal_fused_tensor(runtime, &normed, q4, dense, config)?;
    let output = runtime.add_f32(&input_tensor, &attention)?;
    output.read_f32()
}

pub fn qwen_linear_attention_transformer_block_reference(
    input: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
) -> Result<Vec<f32>> {
    let attention_residual = qwen_linear_attention_residual_reference(input, q4, dense, config)?;
    qwen_post_attention_mlp_residual_reference(
        &attention_residual,
        &dense.post_attention_layernorm_weight,
        &q4.mlp,
        config.rms_norm_epsilon,
    )
}

pub fn qwen_linear_attention_transformer_block_decode_reference(
    input_token: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
    cache: &mut QwenLinearAttentionCache,
) -> Result<Vec<f32>> {
    let seq_len = validate_batched_input(
        input_token,
        config.hidden_size,
        "qwen_linear_attention_transformer_block_decode_reference",
    )?;
    if seq_len != 1 {
        return Err(RuntimeError::new(format!(
            "qwen_linear_attention_transformer_block_decode_reference expected one token, got seq_len {seq_len}"
        ))
        .into());
    }
    let attention_input = qwen_rms_norm_reference(
        input_token,
        &dense.input_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let attention =
        qwen_linear_attention_decode_reference(&attention_input, q4, dense, config, cache)?;
    let attention_residual = add_residual(
        input_token,
        &attention,
        "qwen_linear_attention_transformer_block_decode_reference",
    )?;
    qwen_post_attention_mlp_residual_reference(
        &attention_residual,
        &dense.post_attention_layernorm_weight,
        &q4.mlp,
        config.rms_norm_epsilon,
    )
}

pub fn qwen_linear_attention_transformer_block_decode_metal_cached<'rt>(
    runtime: &'rt MetalRuntime,
    input_token: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
    cache: &mut QwenLinearAttentionMetalCache<'rt>,
) -> Result<Vec<f32>> {
    let dims = infer_linear_attention_dims(
        input_token,
        q4,
        dense,
        config,
        "qwen_linear_attention_transformer_block_decode_metal_cached",
    )?;
    if dims.seq_len != 1 {
        return Err(RuntimeError::new(format!(
            "qwen_linear_attention_transformer_block_decode_metal_cached expected one token, got seq_len {}",
            dims.seq_len
        ))
        .into());
    }
    let input_tensor = runtime.tensor_from_f32_slice([1, dims.hidden_size], input_token)?;
    let output = qwen_linear_attention_transformer_block_decode_metal_cached_tensor_with_dims(
        runtime,
        input_tensor,
        q4,
        dense,
        config,
        cache,
    )?;
    output.read_f32()
}

pub(crate) fn qwen_linear_attention_transformer_block_decode_metal_cached_tensor_with_dims<'rt>(
    runtime: &'rt MetalRuntime,
    input_tensor: Tensor<'rt>,
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
    cache: &mut QwenLinearAttentionMetalCache<'rt>,
) -> Result<Tensor<'rt>> {
    let input_dims = input_tensor.shape().dims();
    if input_dims.len() != 2 {
        return Err(RuntimeError::new(format!(
            "qwen_linear_attention_transformer_block_decode_metal_cached input must have rank 2, got {input_dims:?}"
        ))
        .into());
    }
    let dims = infer_linear_attention_dims_for_seq_len(
        input_dims[0],
        q4,
        dense,
        config,
        "qwen_linear_attention_transformer_block_decode_metal_cached",
    )?;
    if dims.seq_len != 1 || input_dims != [1, dims.hidden_size] {
        return Err(RuntimeError::new(format!(
            "qwen_linear_attention_transformer_block_decode_metal_cached input shape {:?} does not match expected [1, {}]",
            input_dims,
            dims.hidden_size
        ))
        .into());
    }
    let input_norm_weight =
        runtime.tensor_from_f32_slice([dims.hidden_size], &dense.input_layernorm_weight.values)?;
    let attention_input =
        runtime.rms_norm_f32(&input_tensor, &input_norm_weight, config.rms_norm_epsilon)?;
    let attention = qwen_linear_attention_decode_metal_cached_tensor_with_dims(
        runtime,
        &attention_input,
        q4,
        dense,
        config,
        cache,
        dims,
    )?;
    let attention_residual = runtime.add_f32(&input_tensor, &attention)?;
    let post_attention_norm_weight = runtime.tensor_from_f32_slice(
        [dims.hidden_size],
        &dense.post_attention_layernorm_weight.values,
    )?;
    let mlp_input = runtime.rms_norm_f32(
        &attention_residual,
        &post_attention_norm_weight,
        config.rms_norm_epsilon,
    )?;
    let mlp_output = qwen_mlp_metal_fused_tensor(runtime, &mlp_input, &q4.mlp)?;
    runtime.add_f32(&attention_residual, &mlp_output)
}

pub fn qwen_linear_attention_transformer_block_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
) -> Result<Vec<f32>> {
    let batch_size = validate_batched_input(
        input,
        config.hidden_size,
        "qwen_linear_attention_transformer_block_metal_fused",
    )?;
    let input_tensor = runtime.tensor_from_f32_slice([batch_size, config.hidden_size], input)?;
    let output = qwen_linear_attention_transformer_block_metal_fused_tensor(
        runtime,
        input_tensor,
        q4,
        dense,
        config,
    )?;
    output.read_f32()
}

pub(crate) fn qwen_linear_attention_transformer_block_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    input_tensor: Tensor<'rt>,
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
) -> Result<Tensor<'rt>> {
    let input_norm_weight = runtime
        .tensor_from_f32_slice([config.hidden_size], &dense.input_layernorm_weight.values)?;
    let attention_input =
        runtime.rms_norm_f32(&input_tensor, &input_norm_weight, config.rms_norm_epsilon)?;
    let attention =
        qwen_linear_attention_metal_fused_tensor(runtime, &attention_input, q4, dense, config)?;
    let attention_residual = runtime.add_f32(&input_tensor, &attention)?;
    let post_attention_norm_weight = runtime.tensor_from_f32_slice(
        [config.hidden_size],
        &dense.post_attention_layernorm_weight.values,
    )?;
    let mlp_input = runtime.rms_norm_f32(
        &attention_residual,
        &post_attention_norm_weight,
        config.rms_norm_epsilon,
    )?;
    let mlp_output = qwen_mlp_metal_fused_tensor(runtime, &mlp_input, &q4.mlp)?;
    runtime.add_f32(&attention_residual, &mlp_output)
}

pub fn qwen_full_attention_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: &QwenFullAttentionConfig,
) -> Result<Vec<f32>> {
    let batch_size =
        validate_batched_input(input, config.hidden_size, "qwen_full_attention_metal_fused")?;
    let input_tensor = runtime.tensor_from_f32_slice([batch_size, config.hidden_size], input)?;
    let output = qwen_full_attention_metal_fused_tensor(runtime, &input_tensor, q4, dense, config)?;
    output.read_f32()
}

pub fn qwen_full_attention_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: &QwenFullAttentionConfig,
) -> Result<Tensor<'rt>> {
    let prelude = qwen_full_attention_prelude_metal_fused_tensors_impl(
        runtime,
        input,
        q4,
        dense,
        Some(config),
        "qwen_full_attention_metal_fused_tensor",
    )?;
    let context = qwen_full_attention_context_metal_fused_tensor(
        runtime,
        &prelude,
        config.rotary_dim,
        config.rope_theta,
    )?;
    qwen_full_attention_output_metal_fused_tensor(
        runtime,
        &context,
        &prelude.q_gate,
        prelude.batch_size,
        q4,
    )
}

pub fn qwen_full_attention_residual_reference(
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: &QwenFullAttentionConfig,
) -> Result<Vec<f32>> {
    let normed = qwen_rms_norm_reference(
        input,
        &dense.input_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let attention = qwen_full_attention_reference(&normed, q4, dense, config)?;
    add_residual(input, &attention, "qwen_full_attention_residual_reference")
}

pub fn qwen_full_attention_residual_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: &QwenFullAttentionConfig,
) -> Result<Vec<f32>> {
    let batch_size = validate_batched_input(
        input,
        config.hidden_size,
        "qwen_full_attention_residual_metal_fused",
    )?;
    let input_tensor = runtime.tensor_from_f32_slice([batch_size, config.hidden_size], input)?;
    let norm_weight = runtime
        .tensor_from_f32_slice([config.hidden_size], &dense.input_layernorm_weight.values)?;
    let normed = runtime.rms_norm_f32(&input_tensor, &norm_weight, config.rms_norm_epsilon)?;
    let attention = qwen_full_attention_metal_fused_tensor(runtime, &normed, q4, dense, config)?;
    let output = runtime.add_f32(&input_tensor, &attention)?;
    output.read_f32()
}

pub fn qwen_full_attention_transformer_block_reference(
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: &QwenFullAttentionConfig,
) -> Result<Vec<f32>> {
    let attention_residual = qwen_full_attention_residual_reference(input, q4, dense, config)?;
    qwen_post_attention_mlp_residual_reference(
        &attention_residual,
        &dense.post_attention_layernorm_weight,
        &q4.mlp,
        config.rms_norm_epsilon,
    )
}

pub fn qwen_full_attention_transformer_block_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: &QwenFullAttentionConfig,
) -> Result<Vec<f32>> {
    let batch_size = validate_batched_input(
        input,
        config.hidden_size,
        "qwen_full_attention_transformer_block_metal_fused",
    )?;
    let input_tensor = runtime.tensor_from_f32_slice([batch_size, config.hidden_size], input)?;
    let output = qwen_full_attention_transformer_block_metal_fused_tensor(
        runtime,
        input_tensor,
        q4,
        dense,
        config,
    )?;
    output.read_f32()
}

pub(crate) fn qwen_full_attention_transformer_block_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    input_tensor: Tensor<'rt>,
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    config: &QwenFullAttentionConfig,
) -> Result<Tensor<'rt>> {
    let input_norm_weight = runtime
        .tensor_from_f32_slice([config.hidden_size], &dense.input_layernorm_weight.values)?;
    let attention_input =
        runtime.rms_norm_f32(&input_tensor, &input_norm_weight, config.rms_norm_epsilon)?;
    let attention =
        qwen_full_attention_metal_fused_tensor(runtime, &attention_input, q4, dense, config)?;
    let attention_residual = runtime.add_f32(&input_tensor, &attention)?;
    let post_attention_norm_weight = runtime.tensor_from_f32_slice(
        [config.hidden_size],
        &dense.post_attention_layernorm_weight.values,
    )?;
    let mlp_input = runtime.rms_norm_f32(
        &attention_residual,
        &post_attention_norm_weight,
        config.rms_norm_epsilon,
    )?;
    let mlp_output = qwen_mlp_metal_fused_tensor(runtime, &mlp_input, &q4.mlp)?;
    runtime.add_f32(&attention_residual, &mlp_output)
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

fn qwen_full_attention_context_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    prelude: &QwenFullAttentionPreludeTensors<'rt>,
    rotary_dim: usize,
    rope_theta: f32,
) -> Result<Tensor<'rt>> {
    validate_full_attention_tensor_prelude_inputs(
        prelude,
        rotary_dim,
        rope_theta,
        "qwen_full_attention_context_metal_fused_tensor",
    )?;
    let q = runtime.rope_f32(
        &prelude.q,
        prelude.batch_size,
        prelude.num_attention_heads,
        prelude.head_dim,
        rotary_dim,
        rope_theta,
    )?;
    let k = runtime.rope_f32(
        &prelude.k,
        prelude.batch_size,
        prelude.num_key_value_heads,
        prelude.head_dim,
        rotary_dim,
        rope_theta,
    )?;
    runtime.causal_attention_f32(
        &q,
        &k,
        &prelude.v,
        CausalAttentionF32Dispatch {
            seq_len: prelude.batch_size,
            num_heads: prelude.num_attention_heads,
            num_kv_heads: prelude.num_key_value_heads,
            head_dim: prelude.head_dim,
        },
    )
}

pub fn qwen_full_attention_decode_context_reference(
    prelude: &QwenFullAttentionPrelude,
    cache: &mut QwenFullAttentionKvCache,
    config: &QwenFullAttentionConfig,
) -> Result<Vec<f32>> {
    validate_full_attention_decode_inputs(
        prelude,
        cache,
        config,
        "qwen_full_attention_decode_context_reference",
    )?;
    let position_offset = cache.seq_len();
    let q = rope_mlx_nontraditional_reference_with_offset(
        &prelude.q,
        1,
        prelude.num_attention_heads,
        prelude.head_dim,
        config.rotary_dim,
        config.rope_theta,
        position_offset,
    );
    let k = rope_mlx_nontraditional_reference_with_offset(
        &prelude.k,
        1,
        prelude.num_key_value_heads,
        prelude.head_dim,
        config.rotary_dim,
        config.rope_theta,
        position_offset,
    );
    cache.append(&k, &prelude.v, 1)?;
    Ok(decode_attention_reference(
        &q,
        cache.k(),
        cache.v(),
        cache.seq_len(),
        prelude.num_attention_heads,
        prelude.num_key_value_heads,
        prelude.head_dim,
    ))
}

pub fn qwen_full_attention_decode_context_metal_fused(
    runtime: &MetalRuntime,
    prelude: &QwenFullAttentionPrelude,
    cache: &mut QwenFullAttentionKvCache,
    config: &QwenFullAttentionConfig,
) -> Result<Vec<f32>> {
    validate_full_attention_decode_inputs(
        prelude,
        cache,
        config,
        "qwen_full_attention_decode_context_metal_fused",
    )?;
    let position_offset = cache.seq_len();
    let q = runtime
        .tensor_from_f32_slice([prelude.num_attention_heads, prelude.head_dim], &prelude.q)?;
    let k = runtime
        .tensor_from_f32_slice([prelude.num_key_value_heads, prelude.head_dim], &prelude.k)?;
    let q = runtime.rope_f32_with_position_offset(
        &q,
        RopeF32Dispatch {
            seq_len: 1,
            num_heads: prelude.num_attention_heads,
            head_dim: prelude.head_dim,
            rotary_dim: config.rotary_dim,
            theta: config.rope_theta,
        },
        position_offset,
    )?;
    let k = runtime.rope_f32_with_position_offset(
        &k,
        RopeF32Dispatch {
            seq_len: 1,
            num_heads: prelude.num_key_value_heads,
            head_dim: prelude.head_dim,
            rotary_dim: config.rotary_dim,
            theta: config.rope_theta,
        },
        position_offset,
    )?;
    cache.append(&k.read_f32()?, &prelude.v, 1)?;
    let cached_k = runtime.tensor_from_f32_slice(
        [
            cache.seq_len() * prelude.num_key_value_heads,
            prelude.head_dim,
        ],
        cache.k(),
    )?;
    let cached_v = runtime.tensor_from_f32_slice(
        [
            cache.seq_len() * prelude.num_key_value_heads,
            prelude.head_dim,
        ],
        cache.v(),
    )?;
    let output = runtime.decode_attention_f32(
        &q,
        &cached_k,
        &cached_v,
        DecodeAttentionF32Dispatch {
            kv_len: cache.seq_len(),
            num_heads: prelude.num_attention_heads,
            num_kv_heads: prelude.num_key_value_heads,
            head_dim: prelude.head_dim,
        },
    )?;
    output.read_f32()
}

pub fn qwen_full_attention_decode_context_metal_cached<'rt>(
    runtime: &'rt MetalRuntime,
    prelude: &QwenFullAttentionPrelude,
    cache: &mut QwenFullAttentionMetalKvCache<'rt>,
    config: &QwenFullAttentionConfig,
) -> Result<Vec<f32>> {
    validate_full_attention_metal_decode_inputs(
        prelude,
        cache,
        config,
        "qwen_full_attention_decode_context_metal_cached",
    )?;
    let position_offset = cache.seq_len();
    let q = runtime
        .tensor_from_f32_slice([prelude.num_attention_heads, prelude.head_dim], &prelude.q)?;
    let k = runtime
        .tensor_from_f32_slice([prelude.num_key_value_heads, prelude.head_dim], &prelude.k)?;
    let v = runtime
        .tensor_from_f32_slice([prelude.num_key_value_heads, prelude.head_dim], &prelude.v)?;
    let q = runtime.rope_f32_with_position_offset(
        &q,
        RopeF32Dispatch {
            seq_len: 1,
            num_heads: prelude.num_attention_heads,
            head_dim: prelude.head_dim,
            rotary_dim: config.rotary_dim,
            theta: config.rope_theta,
        },
        position_offset,
    )?;
    let k = runtime.rope_f32_with_position_offset(
        &k,
        RopeF32Dispatch {
            seq_len: 1,
            num_heads: prelude.num_key_value_heads,
            head_dim: prelude.head_dim,
            rotary_dim: config.rotary_dim,
            theta: config.rope_theta,
        },
        position_offset,
    )?;
    runtime.append_f32_kv_cache(cache.runtime_cache_mut(), &k, &v)?;
    let output = runtime.decode_attention_f32_cached(
        &q,
        cache.runtime_cache(),
        prelude.num_attention_heads,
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

fn qwen_full_attention_output_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    attention_output: &Tensor<'rt>,
    q_gate: &Tensor<'rt>,
    batch_size: usize,
    q4: &QwenMlxFullAttentionLayerQ4Weights,
) -> Result<Tensor<'rt>> {
    let input_features = q4.o_proj.matrix.in_features();
    validate_full_attention_output_tensor_inputs(
        attention_output,
        q_gate,
        batch_size,
        input_features,
        "qwen_full_attention_output_metal_fused_tensor",
    )?;
    let gated = runtime.sigmoid_mul_f32(q_gate, attention_output)?;
    let gated = gated.reshape([batch_size, input_features])?;
    let output_weight = runtime.upload_q4_affine(&q4.o_proj.matrix)?;
    runtime.linear_q4_fused(&gated, &output_weight, None)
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
    let down_weight = runtime.upload_q4_affine(&mlp.down_proj.matrix)?;
    runtime.mlp_q4_fused(input, &gate_weight, &up_weight, &down_weight)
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

fn add_residual(residual: &[f32], update: &[f32], op: &str) -> Result<Vec<f32>> {
    if residual.len() != update.len() {
        return Err(RuntimeError::new(format!(
            "{op} update count {} does not match residual count {}",
            update.len(),
            residual.len()
        ))
        .into());
    }
    Ok(residual
        .iter()
        .zip(update.iter())
        .map(|(residual, update)| residual + update)
        .collect())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LinearAttentionDims {
    seq_len: usize,
    hidden_size: usize,
    num_key_heads: usize,
    num_value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    key_value_features: usize,
    value_features: usize,
    qkv_features: usize,
    gate_features: usize,
    conv_kernel_dim: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FullAttentionDims {
    batch_size: usize,
    hidden_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
}

fn infer_linear_attention_dims(
    input: &[f32],
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
    op: &str,
) -> Result<LinearAttentionDims> {
    let seq_len = validate_batched_input(input, config.hidden_size, op)?;
    infer_linear_attention_dims_for_seq_len(seq_len, q4, dense, config, op)
}

fn infer_linear_attention_dims_for_seq_len(
    seq_len: usize,
    q4: &QwenMlxLinearAttentionLayerQ4Weights,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
    op: &str,
) -> Result<LinearAttentionDims> {
    if config.hidden_size == 0
        || config.num_key_heads == 0
        || config.num_value_heads == 0
        || config.key_head_dim == 0
        || config.value_head_dim == 0
        || config.conv_kernel_dim == 0
    {
        return Err(RuntimeError::new(format!("{op} config dimensions must be > 0")).into());
    }
    if !config.num_value_heads.is_multiple_of(config.num_key_heads) {
        return Err(RuntimeError::new(format!(
            "{op} num_value_heads {} must be divisible by num_key_heads {}",
            config.num_value_heads, config.num_key_heads
        ))
        .into());
    }
    let key_value_features = config
        .num_key_heads
        .checked_mul(config.key_head_dim)
        .ok_or_else(|| RuntimeError::new(format!("{op} key/value feature count overflow")))?;
    let value_features = config
        .num_value_heads
        .checked_mul(config.value_head_dim)
        .ok_or_else(|| RuntimeError::new(format!("{op} value feature count overflow")))?;
    let qkv_features = key_value_features
        .checked_mul(2)
        .and_then(|features| features.checked_add(value_features))
        .ok_or_else(|| RuntimeError::new(format!("{op} qkv feature count overflow")))?;
    if config.key_value_features != key_value_features
        || config.value_features != value_features
        || config.qkv_features != qkv_features
        || config.gate_features != config.num_value_heads
        || config.linear_norm_features != config.value_head_dim
    {
        return Err(
            RuntimeError::new(format!("{op} config derived dimensions are inconsistent")).into(),
        );
    }
    if !config.rms_norm_epsilon.is_finite() || config.rms_norm_epsilon <= 0.0 {
        return Err(RuntimeError::new(format!(
            "{op} rms_norm_epsilon {} must be finite and > 0",
            config.rms_norm_epsilon
        ))
        .into());
    }

    expect_q4_matrix_shape(
        &q4.in_proj_qkv,
        qkv_features,
        config.hidden_size,
        op,
        "in_proj_qkv",
    )?;
    expect_q4_matrix_shape(
        &q4.in_proj_z,
        value_features,
        config.hidden_size,
        op,
        "in_proj_z",
    )?;
    expect_q4_matrix_shape(
        &q4.in_proj_a,
        config.num_value_heads,
        config.hidden_size,
        op,
        "in_proj_a",
    )?;
    expect_q4_matrix_shape(
        &q4.in_proj_b,
        config.num_value_heads,
        config.hidden_size,
        op,
        "in_proj_b",
    )?;
    expect_q4_matrix_shape(
        &q4.out_proj,
        config.hidden_size,
        value_features,
        op,
        "out_proj",
    )?;
    expect_rank1_dense_len(&dense.a_log, op, "linear_attn.A_log")?;
    expect_rank1_dense_len(&dense.dt_bias, op, "linear_attn.dt_bias")?;
    expect_rank1_dense_len(&dense.linear_attn_norm_weight, op, "linear_attn.norm")?;
    expect_dense_len(
        &dense.a_log,
        config.num_value_heads,
        op,
        "linear_attn.A_log",
    )?;
    expect_dense_len(
        &dense.dt_bias,
        config.num_value_heads,
        op,
        "linear_attn.dt_bias",
    )?;
    expect_dense_len(
        &dense.linear_attn_norm_weight,
        config.value_head_dim,
        op,
        "linear_attn.norm",
    )?;
    expect_dense_shape(
        &dense.conv1d_weight,
        &[qkv_features, config.conv_kernel_dim, 1],
        op,
        "linear_attn.conv1d.weight",
    )?;

    Ok(LinearAttentionDims {
        seq_len,
        hidden_size: config.hidden_size,
        num_key_heads: config.num_key_heads,
        num_value_heads: config.num_value_heads,
        key_head_dim: config.key_head_dim,
        value_head_dim: config.value_head_dim,
        key_value_features,
        value_features,
        qkv_features,
        gate_features: config.gate_features,
        conv_kernel_dim: config.conv_kernel_dim,
    })
}

fn expect_q4_matrix_shape(
    tensor: &crate::loader::LoadedMlxQ4AffineTensor,
    out_features: usize,
    in_features: usize,
    op: &str,
    name: &str,
) -> Result<()> {
    if tensor.matrix.out_features() != out_features || tensor.matrix.in_features() != in_features {
        return Err(RuntimeError::new(format!(
            "{op} {name} shape [{},{}] does not match expected [{out_features},{in_features}]",
            tensor.matrix.out_features(),
            tensor.matrix.in_features()
        ))
        .into());
    }
    Ok(())
}

fn expect_dense_len(tensor: &LoadedMlxDenseTensor, len: usize, op: &str, name: &str) -> Result<()> {
    if tensor.values.len() != len {
        return Err(RuntimeError::new(format!(
            "{op} {name} value count {} does not match expected {len}",
            tensor.values.len()
        ))
        .into());
    }
    if tensor.metadata.shape.as_slice() != [len] {
        return Err(RuntimeError::new(format!(
            "{op} {name} shape {:?} does not match expected [{len}]",
            tensor.metadata.shape
        ))
        .into());
    }
    Ok(())
}

fn expect_dense_shape(
    tensor: &LoadedMlxDenseTensor,
    shape: &[usize],
    op: &str,
    name: &str,
) -> Result<()> {
    if tensor.metadata.shape != shape {
        return Err(RuntimeError::new(format!(
            "{op} {name} shape {:?} does not match expected {shape:?}",
            tensor.metadata.shape
        ))
        .into());
    }
    let element_count = shape.iter().try_fold(1_usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| RuntimeError::new(format!("{op} {name} element count overflow")))
    })?;
    if tensor.values.len() != element_count {
        return Err(RuntimeError::new(format!(
            "{op} {name} value count {} does not match expected {element_count}",
            tensor.values.len()
        ))
        .into());
    }
    Ok(())
}

fn linear_attention_depthwise_conv1d_silu_reference(
    qkv: &[f32],
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    seq_len: usize,
    channels: usize,
    kernel_dim: usize,
) -> Result<Vec<f32>> {
    let expected_input_count = seq_len
        .checked_mul(channels)
        .ok_or_else(|| RuntimeError::new("linear attention conv input count overflow"))?;
    if qkv.len() != expected_input_count {
        return Err(RuntimeError::new(format!(
            "linear attention conv input count {} does not match expected {expected_input_count}",
            qkv.len()
        ))
        .into());
    }
    let mut output = vec![0.0_f32; expected_input_count];
    for token in 0..seq_len {
        for channel in 0..channels {
            let mut sum = 0.0_f32;
            for kernel_index in 0..kernel_dim {
                let conv_input_index = token + kernel_index;
                if conv_input_index + 1 >= kernel_dim {
                    let source_token = conv_input_index + 1 - kernel_dim;
                    if source_token < seq_len {
                        let input_index = source_token * channels + channel;
                        let weight_index = channel * kernel_dim + kernel_index;
                        sum += qkv[input_index] * dense.conv1d_weight.values[weight_index];
                    }
                }
            }
            output[token * channels + channel] = silu(sum);
        }
    }
    Ok(output)
}

fn linear_attention_decode_conv1d_silu_reference(
    qkv: &[f32],
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    dims: LinearAttentionDims,
    history: &[f32],
    history_len: usize,
) -> Result<Vec<f32>> {
    if qkv.len() != dims.qkv_features {
        return Err(RuntimeError::new(format!(
            "linear attention decode conv qkv count {} does not match qkv_features {}",
            qkv.len(),
            dims.qkv_features
        ))
        .into());
    }
    let history_capacity = dims.conv_kernel_dim - 1;
    if history_len > history_capacity {
        return Err(RuntimeError::new(format!(
            "linear attention decode conv history_len {history_len} exceeds capacity {history_capacity}"
        ))
        .into());
    }
    let expected_history = history_len
        .checked_mul(dims.qkv_features)
        .ok_or_else(|| RuntimeError::new("linear attention decode conv history count overflow"))?;
    if history.len() != expected_history {
        return Err(RuntimeError::new(format!(
            "linear attention decode conv history count {} does not match expected {expected_history}",
            history.len()
        ))
        .into());
    }

    let mut output = vec![0.0_f32; dims.qkv_features];
    for channel in 0..dims.qkv_features {
        let mut sum = 0.0_f32;
        for kernel_index in 0..dims.conv_kernel_dim {
            let lag = dims.conv_kernel_dim - 1 - kernel_index;
            let source = if lag == 0 {
                qkv[channel]
            } else if lag <= history_len {
                let history_row = history_len - lag;
                history[history_row * dims.qkv_features + channel]
            } else {
                continue;
            };
            sum +=
                source * dense.conv1d_weight.values[channel * dims.conv_kernel_dim + kernel_index];
        }
        output[channel] = silu(sum);
    }
    Ok(output)
}

fn linear_attention_split_qkv(
    conv_out: &[f32],
    dims: LinearAttentionDims,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut q = Vec::with_capacity(dims.seq_len * dims.key_value_features);
    let mut k = Vec::with_capacity(dims.seq_len * dims.key_value_features);
    let mut v = Vec::with_capacity(dims.seq_len * dims.value_features);
    for token in 0..dims.seq_len {
        let base = token * dims.qkv_features;
        q.extend_from_slice(&conv_out[base..base + dims.key_value_features]);
        k.extend_from_slice(
            &conv_out[base + dims.key_value_features..base + 2 * dims.key_value_features],
        );
        v.extend_from_slice(
            &conv_out[base + 2 * dims.key_value_features..base + dims.qkv_features],
        );
    }
    (q, k, v)
}

fn linear_attention_qk_rms_norm_scale(
    input: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    is_query: bool,
) -> Vec<f32> {
    let inv_scale = (head_dim as f32).sqrt().recip();
    let output_scale = if is_query {
        inv_scale * inv_scale
    } else {
        inv_scale
    };
    let mut output = Vec::with_capacity(input.len());
    for row in input.chunks_exact(head_dim).take(seq_len * num_heads) {
        let mean_square = row.iter().map(|value| value * value).sum::<f32>() / head_dim as f32;
        let scale = (mean_square + 1.0e-6).sqrt().recip() * output_scale;
        output.extend(row.iter().map(|value| value * scale));
    }
    output
}

fn gated_delta_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    dims: LinearAttentionDims,
) -> Result<Vec<f32>> {
    let repeat = dims.num_value_heads / dims.num_key_heads;
    let mut state = vec![0.0_f32; dims.num_value_heads * dims.value_head_dim * dims.key_head_dim];
    let mut y = vec![0.0_f32; dims.seq_len * dims.value_features];

    for token in 0..dims.seq_len {
        for value_head in 0..dims.num_value_heads {
            let key_head = value_head / repeat;
            let a_value = a[token * dims.gate_features + value_head];
            let b_value = b[token * dims.gate_features + value_head];
            let g = (-(dense.a_log.values[value_head].exp()
                * softplus(a_value + dense.dt_bias.values[value_head])))
            .exp();
            let beta = sigmoid(b_value);

            for value_dim in 0..dims.value_head_dim {
                for key_dim in 0..dims.key_head_dim {
                    let state_index = (value_head * dims.value_head_dim + value_dim)
                        * dims.key_head_dim
                        + key_dim;
                    state[state_index] *= g;
                }
            }

            for value_dim in 0..dims.value_head_dim {
                let mut kv_mem = 0.0_f32;
                for key_dim in 0..dims.key_head_dim {
                    let state_index = (value_head * dims.value_head_dim + value_dim)
                        * dims.key_head_dim
                        + key_dim;
                    let k_index =
                        (token * dims.num_key_heads + key_head) * dims.key_head_dim + key_dim;
                    kv_mem += state[state_index] * k[k_index];
                }

                let v_index =
                    (token * dims.num_value_heads + value_head) * dims.value_head_dim + value_dim;
                let delta = (v[v_index] - kv_mem) * beta;
                for key_dim in 0..dims.key_head_dim {
                    let state_index = (value_head * dims.value_head_dim + value_dim)
                        * dims.key_head_dim
                        + key_dim;
                    let k_index =
                        (token * dims.num_key_heads + key_head) * dims.key_head_dim + key_dim;
                    state[state_index] += k[k_index] * delta;
                }

                let mut output_value = 0.0_f32;
                for key_dim in 0..dims.key_head_dim {
                    let state_index = (value_head * dims.value_head_dim + value_dim)
                        * dims.key_head_dim
                        + key_dim;
                    let q_index =
                        (token * dims.num_key_heads + key_head) * dims.key_head_dim + key_dim;
                    output_value += state[state_index] * q[q_index];
                }
                y[v_index] = output_value;
            }
        }
    }

    Ok(y)
}

fn gated_delta_decode_reference(
    step: LinearAttentionDecodeStep<'_>,
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    dims: LinearAttentionDims,
    cache: &mut QwenLinearAttentionCache,
) -> Result<Vec<f32>> {
    let repeat = dims.num_value_heads / dims.num_key_heads;
    let expected_state = dims
        .num_value_heads
        .checked_mul(dims.value_head_dim)
        .and_then(|value| value.checked_mul(dims.key_head_dim))
        .ok_or_else(|| RuntimeError::new("linear attention decode state count overflow"))?;
    if cache.recurrent_state().len() != expected_state {
        return Err(RuntimeError::new(format!(
            "linear attention decode state count {} does not match expected {expected_state}",
            cache.recurrent_state().len()
        ))
        .into());
    }
    if step.q.len() != dims.key_value_features
        || step.k.len() != dims.key_value_features
        || step.v.len() != dims.value_features
        || step.a.len() != dims.gate_features
        || step.b.len() != dims.gate_features
    {
        return Err(
            RuntimeError::new("linear attention decode tensor counts are inconsistent").into(),
        );
    }

    let state = cache.recurrent_state_mut();
    let mut y = vec![0.0_f32; dims.value_features];
    for value_head in 0..dims.num_value_heads {
        let key_head = value_head / repeat;
        let a_value = step.a[value_head];
        let b_value = step.b[value_head];
        let g = (-(dense.a_log.values[value_head].exp()
            * softplus(a_value + dense.dt_bias.values[value_head])))
        .exp();
        let beta = sigmoid(b_value);

        for value_dim in 0..dims.value_head_dim {
            for key_dim in 0..dims.key_head_dim {
                let state_index =
                    (value_head * dims.value_head_dim + value_dim) * dims.key_head_dim + key_dim;
                state[state_index] *= g;
            }
        }

        for value_dim in 0..dims.value_head_dim {
            let mut kv_mem = 0.0_f32;
            for key_dim in 0..dims.key_head_dim {
                let state_index =
                    (value_head * dims.value_head_dim + value_dim) * dims.key_head_dim + key_dim;
                let k_index = key_head * dims.key_head_dim + key_dim;
                kv_mem += state[state_index] * step.k[k_index];
            }

            let v_index = value_head * dims.value_head_dim + value_dim;
            let delta = (step.v[v_index] - kv_mem) * beta;
            for key_dim in 0..dims.key_head_dim {
                let state_index =
                    (value_head * dims.value_head_dim + value_dim) * dims.key_head_dim + key_dim;
                let k_index = key_head * dims.key_head_dim + key_dim;
                state[state_index] += step.k[k_index] * delta;
            }

            let mut output_value = 0.0_f32;
            for key_dim in 0..dims.key_head_dim {
                let state_index =
                    (value_head * dims.value_head_dim + value_dim) * dims.key_head_dim + key_dim;
                let q_index = key_head * dims.key_head_dim + key_dim;
                output_value += state[state_index] * step.q[q_index];
            }
            y[v_index] = output_value;
        }
    }

    Ok(y)
}

fn linear_attention_rms_norm_gated_reference(
    y: &[f32],
    z: &[f32],
    dense: &QwenMlxLinearAttentionLayerDenseWeights,
    config: &QwenLinearAttentionConfig,
    dims: LinearAttentionDims,
) -> Result<Vec<f32>> {
    if y.len() != dims.seq_len * dims.value_features || z.len() != y.len() {
        return Err(RuntimeError::new(format!(
            "linear attention RMSNormGated y count {} and z count {} must both equal {}",
            y.len(),
            z.len(),
            dims.seq_len * dims.value_features
        ))
        .into());
    }

    let mut output = Vec::with_capacity(y.len());
    for row_index in 0..(dims.seq_len * dims.num_value_heads) {
        let row = &y[row_index * dims.value_head_dim..(row_index + 1) * dims.value_head_dim];
        let mean_square =
            row.iter().map(|value| value * value).sum::<f32>() / dims.value_head_dim as f32;
        let scale = (mean_square + config.rms_norm_epsilon).sqrt().recip();
        for value_dim in 0..dims.value_head_dim {
            let index = row_index * dims.value_head_dim + value_dim;
            let normed = y[index] * scale * dense.linear_attn_norm_weight.values[value_dim];
            output.push(silu(z[index]) * normed);
        }
    }
    Ok(output)
}

fn infer_full_attention_dims(
    input: &[f32],
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    op: &str,
) -> Result<FullAttentionDims> {
    let hidden_size = q4.q_proj.matrix.in_features();
    let batch_size = validate_batched_input(input, hidden_size, op)?;
    infer_full_attention_dims_for_batch(batch_size, hidden_size, q4, dense, op)
}

fn infer_full_attention_tensor_dims(
    input: &Tensor<'_>,
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    op: &str,
) -> Result<FullAttentionDims> {
    let hidden_size = q4.q_proj.matrix.in_features();
    if hidden_size == 0 {
        return Err(RuntimeError::new(format!("{op} hidden size must be > 0")).into());
    }
    let input_dims = input.shape().dims();
    if input_dims.len() != 2 {
        return Err(RuntimeError::new(format!(
            "{op} input must have rank 2, got shape {input_dims:?}"
        ))
        .into());
    }
    if input_dims[1] != hidden_size {
        return Err(RuntimeError::new(format!(
            "{op} input hidden size {} does not match expected {hidden_size}",
            input_dims[1]
        ))
        .into());
    }
    infer_full_attention_dims_for_batch(input_dims[0], hidden_size, q4, dense, op)
}

fn infer_full_attention_dims_for_batch(
    batch_size: usize,
    hidden_size: usize,
    q4: &QwenMlxFullAttentionLayerQ4Weights,
    dense: &QwenMlxFullAttentionLayerDenseWeights,
    op: &str,
) -> Result<FullAttentionDims> {
    let head_dim = expect_rank1_dense_len(&dense.q_norm_weight, op, "q_norm")?;
    let k_head_dim = expect_rank1_dense_len(&dense.k_norm_weight, op, "k_norm")?;
    if head_dim != k_head_dim {
        return Err(RuntimeError::new(format!(
            "{op} q_norm head_dim {head_dim} does not match k_norm head_dim {k_head_dim}"
        ))
        .into());
    }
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

fn validate_full_attention_config_matches_dims(
    config: &QwenFullAttentionConfig,
    dims: FullAttentionDims,
    op: &str,
) -> Result<()> {
    if config.hidden_size != dims.hidden_size {
        return Err(RuntimeError::new(format!(
            "{op} config hidden_size {} does not match inferred hidden_size {}",
            config.hidden_size, dims.hidden_size
        ))
        .into());
    }
    if config.num_attention_heads != dims.num_attention_heads {
        return Err(RuntimeError::new(format!(
            "{op} config num_attention_heads {} does not match inferred num_attention_heads {}",
            config.num_attention_heads, dims.num_attention_heads
        ))
        .into());
    }
    if config.num_key_value_heads != dims.num_key_value_heads {
        return Err(RuntimeError::new(format!(
            "{op} config num_key_value_heads {} does not match inferred num_key_value_heads {}",
            config.num_key_value_heads, dims.num_key_value_heads
        ))
        .into());
    }
    if config.head_dim != dims.head_dim {
        return Err(RuntimeError::new(format!(
            "{op} config head_dim {} does not match inferred head_dim {}",
            config.head_dim, dims.head_dim
        ))
        .into());
    }
    Ok(())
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

fn validate_full_attention_tensor_prelude_inputs(
    prelude: &QwenFullAttentionPreludeTensors<'_>,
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
    let q_rows = prelude
        .batch_size
        .checked_mul(prelude.num_attention_heads)
        .ok_or_else(|| RuntimeError::new(format!("{op} q row count overflow")))?;
    let kv_rows = prelude
        .batch_size
        .checked_mul(prelude.num_key_value_heads)
        .ok_or_else(|| RuntimeError::new(format!("{op} kv row count overflow")))?;
    if prelude.q.shape().dims() != [q_rows, prelude.head_dim] {
        return Err(RuntimeError::new(format!(
            "{op} q shape {:?} does not match expected [{q_rows}, {}]",
            prelude.q.shape().dims(),
            prelude.head_dim
        ))
        .into());
    }
    if prelude.q_gate.shape().dims() != [q_rows, prelude.head_dim] {
        return Err(RuntimeError::new(format!(
            "{op} q_gate shape {:?} does not match expected [{q_rows}, {}]",
            prelude.q_gate.shape().dims(),
            prelude.head_dim
        ))
        .into());
    }
    if prelude.k.shape().dims() != [kv_rows, prelude.head_dim] {
        return Err(RuntimeError::new(format!(
            "{op} k shape {:?} does not match expected [{kv_rows}, {}]",
            prelude.k.shape().dims(),
            prelude.head_dim
        ))
        .into());
    }
    if prelude.v.shape().dims() != [kv_rows, prelude.head_dim] {
        return Err(RuntimeError::new(format!(
            "{op} v shape {:?} does not match expected [{kv_rows}, {}]",
            prelude.v.shape().dims(),
            prelude.head_dim
        ))
        .into());
    }
    Ok(())
}

fn validate_full_attention_output_tensor_inputs(
    attention_output: &Tensor<'_>,
    q_gate: &Tensor<'_>,
    batch_size: usize,
    input_features: usize,
    op: &str,
) -> Result<()> {
    if batch_size == 0 || input_features == 0 {
        return Err(
            RuntimeError::new(format!("{op} batch_size and input_features must be > 0")).into(),
        );
    }
    if attention_output.shape() != q_gate.shape() {
        return Err(RuntimeError::new(format!(
            "{op} attention output shape {:?} does not match q_gate shape {:?}",
            attention_output.shape().dims(),
            q_gate.shape().dims()
        ))
        .into());
    }
    let expected_count = batch_size
        .checked_mul(input_features)
        .ok_or_else(|| RuntimeError::new(format!("{op} output element count overflow")))?;
    if attention_output.element_count() != expected_count {
        return Err(RuntimeError::new(format!(
            "{op} attention output count {} does not match expected {expected_count}",
            attention_output.element_count()
        ))
        .into());
    }
    Ok(())
}

fn validate_full_attention_decode_inputs(
    prelude: &QwenFullAttentionPrelude,
    cache: &QwenFullAttentionKvCache,
    config: &QwenFullAttentionConfig,
    op: &str,
) -> Result<()> {
    validate_full_attention_core_inputs(prelude, config.rotary_dim, config.rope_theta, op)?;
    if prelude.batch_size != 1 {
        return Err(RuntimeError::new(format!(
            "{op} supports single-token decode, got batch_size {}",
            prelude.batch_size
        ))
        .into());
    }
    if cache.num_key_value_heads() != prelude.num_key_value_heads {
        return Err(RuntimeError::new(format!(
            "{op} cache num_key_value_heads {} does not match prelude {}",
            cache.num_key_value_heads(),
            prelude.num_key_value_heads
        ))
        .into());
    }
    if cache.head_dim() != prelude.head_dim {
        return Err(RuntimeError::new(format!(
            "{op} cache head_dim {} does not match prelude {}",
            cache.head_dim(),
            prelude.head_dim
        ))
        .into());
    }
    if config.num_attention_heads != prelude.num_attention_heads
        || config.num_key_value_heads != prelude.num_key_value_heads
        || config.head_dim != prelude.head_dim
    {
        return Err(RuntimeError::new(format!(
            "{op} config attention dimensions do not match prelude"
        ))
        .into());
    }
    Ok(())
}

fn validate_full_attention_metal_decode_inputs(
    prelude: &QwenFullAttentionPrelude,
    cache: &QwenFullAttentionMetalKvCache<'_>,
    config: &QwenFullAttentionConfig,
    op: &str,
) -> Result<()> {
    validate_full_attention_core_inputs(prelude, config.rotary_dim, config.rope_theta, op)?;
    if prelude.batch_size != 1 {
        return Err(RuntimeError::new(format!(
            "{op} supports single-token decode, got batch_size {}",
            prelude.batch_size
        ))
        .into());
    }
    if cache.num_key_value_heads() != prelude.num_key_value_heads {
        return Err(RuntimeError::new(format!(
            "{op} cache num_key_value_heads {} does not match prelude {}",
            cache.num_key_value_heads(),
            prelude.num_key_value_heads
        ))
        .into());
    }
    if cache.head_dim() != prelude.head_dim {
        return Err(RuntimeError::new(format!(
            "{op} cache head_dim {} does not match prelude {}",
            cache.head_dim(),
            prelude.head_dim
        ))
        .into());
    }
    if config.num_attention_heads != prelude.num_attention_heads
        || config.num_key_value_heads != prelude.num_key_value_heads
        || config.head_dim != prelude.head_dim
    {
        return Err(RuntimeError::new(format!(
            "{op} config attention dimensions do not match prelude"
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
    rope_mlx_nontraditional_reference_with_offset(
        input, seq_len, num_heads, head_dim, rotary_dim, theta, 0,
    )
}

fn rope_mlx_nontraditional_reference_with_offset(
    input: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    position_offset: usize,
) -> Vec<f32> {
    let mut output = input.to_vec();
    let half_rotary = rotary_dim / 2;
    for token in 0..seq_len {
        for head in 0..num_heads {
            let base = (token * num_heads + head) * head_dim;
            for pair in 0..half_rotary {
                let inv_freq = theta.powf(-(pair as f32) / half_rotary as f32);
                let angle = (position_offset + token) as f32 * inv_freq;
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

fn decode_attention_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0_f32; q.len()];
    let scale = (head_dim as f32).sqrt().recip();
    for head in 0..num_heads {
        let kv_head = head * num_kv_heads / num_heads;
        let q_base = head * head_dim;
        let mut max_score = f32::NEG_INFINITY;
        for key_pos in 0..kv_len {
            let k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            let mut score = 0.0_f32;
            for dim in 0..head_dim {
                score += q[q_base + dim] * k[k_base + dim];
            }
            max_score = max_score.max(score * scale);
        }
        let mut denominator = 0.0_f32;
        for key_pos in 0..kv_len {
            let k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            let mut score = 0.0_f32;
            for dim in 0..head_dim {
                score += q[q_base + dim] * k[k_base + dim];
            }
            denominator += ((score * scale) - max_score).exp();
        }
        for dim in 0..head_dim {
            let mut weighted_sum = 0.0_f32;
            for key_pos in 0..kv_len {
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

fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        value.exp().ln_1p()
    }
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}
