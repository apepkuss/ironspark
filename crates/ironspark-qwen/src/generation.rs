//! Qwen generation boundary.

use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::tensor::Tensor;
use ironspark_runtime::Result;

use crate::forward::{
    qwen_full_attention_transformer_block_metal_fused_tensor,
    qwen_full_attention_transformer_block_reference,
    qwen_linear_attention_transformer_block_decode_metal_cached_tensor_with_dims,
    qwen_linear_attention_transformer_block_decode_reference,
    qwen_linear_attention_transformer_block_metal_fused_tensor,
    qwen_linear_attention_transformer_block_reference, qwen_rms_norm_reference,
    QwenFullAttentionConfig, QwenLinearAttentionConfig,
};
use crate::kv_cache::{QwenLinearAttentionCache, QwenLinearAttentionMetalCache};
use crate::model::{QwenMlxLayerWeights, QwenMlxModelWeights};

/// Decode cache stack for linear-attention-only Qwen models.
pub struct QwenMlxLinearDecodeCache {
    layer_caches: Vec<QwenLinearAttentionCache>,
}

impl QwenMlxLinearDecodeCache {
    pub fn new(model: &QwenMlxModelWeights) -> Result<Self> {
        validate_model_layout(model, "QwenMlxLinearDecodeCache::new")?;
        let linear_config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
        let mut layer_caches = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            match layer {
                QwenMlxLayerWeights::LinearAttention(_) => {
                    layer_caches.push(QwenLinearAttentionCache::new(
                        linear_config.num_key_heads,
                        linear_config.num_value_heads,
                        linear_config.key_head_dim,
                        linear_config.value_head_dim,
                        linear_config.qkv_features,
                        linear_config.conv_kernel_dim,
                    )?);
                }
                QwenMlxLayerWeights::FullAttention(_) => {
                    return Err(RuntimeError::new(
                        "QwenMlxLinearDecodeCache only supports linear_attention layers",
                    )
                    .into());
                }
            }
        }
        Ok(Self { layer_caches })
    }
}

/// Metal decode cache stack for linear-attention-only Qwen models.
pub struct QwenMlxLinearMetalDecodeCache<'rt> {
    layer_caches: Vec<QwenLinearAttentionMetalCache<'rt>>,
}

impl<'rt> QwenMlxLinearMetalDecodeCache<'rt> {
    pub fn new(runtime: &'rt MetalRuntime, model: &QwenMlxModelWeights) -> Result<Self> {
        validate_model_layout(model, "QwenMlxLinearMetalDecodeCache::new")?;
        let linear_config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
        let mut layer_caches = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            match layer {
                QwenMlxLayerWeights::LinearAttention(_) => {
                    layer_caches.push(QwenLinearAttentionMetalCache::new(
                        runtime,
                        linear_config.num_key_heads,
                        linear_config.num_value_heads,
                        linear_config.key_head_dim,
                        linear_config.value_head_dim,
                        linear_config.qkv_features,
                        linear_config.conv_kernel_dim,
                    )?);
                }
                QwenMlxLayerWeights::FullAttention(_) => {
                    return Err(RuntimeError::new(
                        "QwenMlxLinearMetalDecodeCache only supports linear_attention layers",
                    )
                    .into());
                }
            }
        }
        Ok(Self { layer_caches })
    }
}

/// Run the loaded Qwen text model from embedded hidden states to final norm.
pub fn qwen_mlx_model_hidden_reference(
    input: &[f32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    validate_model_layout(model, "qwen_mlx_model_hidden_reference")?;
    validate_model_hidden_input(input, model, "qwen_mlx_model_hidden_reference")?;

    let full_config = QwenFullAttentionConfig::from_text_config(&model.config.text_config)?;
    let linear_config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
    let mut hidden = input.to_vec();
    for layer in &model.layers {
        hidden = match layer {
            QwenMlxLayerWeights::FullAttention(layer) => {
                qwen_full_attention_transformer_block_reference(
                    &hidden,
                    &layer.q4,
                    &layer.dense,
                    &full_config,
                )?
            }
            QwenMlxLayerWeights::LinearAttention(layer) => {
                qwen_linear_attention_transformer_block_reference(
                    &hidden,
                    &layer.q4,
                    &layer.dense,
                    &linear_config,
                )?
            }
        };
    }

    qwen_rms_norm_reference(
        &hidden,
        &model.norm_weight,
        model.config.text_config.rms_norm_eps,
    )
}

/// Run the loaded Qwen text model on Metal from embedded hidden states to final norm.
pub fn qwen_mlx_model_hidden_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    let seq_len = validate_model_hidden_input(input, model, "qwen_mlx_model_hidden_metal_fused")?;
    let input_tensor =
        runtime.tensor_from_f32_slice([seq_len, model.config.text_config.hidden_size], input)?;
    let output = qwen_mlx_model_hidden_metal_fused_tensor(runtime, input_tensor, model)?;
    output.read_f32()
}

/// Gather token embeddings from the tied q4 embedding matrix with the reference path.
pub fn qwen_mlx_embed_tokens_reference(
    token_ids: &[u32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    validate_tied_embedding_shape(model, "qwen_mlx_embed_tokens_reference")?;
    validate_token_ids(token_ids, model, "qwen_mlx_embed_tokens_reference")?;
    let hidden_size = model.config.text_config.hidden_size;
    let dequantized = model.embed_tokens.matrix.dequantize_f32()?;
    let mut output = Vec::with_capacity(token_ids.len() * hidden_size);
    for token_id in token_ids {
        let token_id = *token_id as usize;
        let start = token_id
            .checked_mul(hidden_size)
            .ok_or_else(|| RuntimeError::new("qwen_mlx_embed_tokens_reference row overflow"))?;
        output.extend_from_slice(&dequantized[start..start + hidden_size]);
    }
    Ok(output)
}

/// Gather token embeddings from the tied q4 embedding matrix on Metal.
pub fn qwen_mlx_embed_tokens_metal_fused(
    runtime: &MetalRuntime,
    token_ids: &[u32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    let output = qwen_mlx_embed_tokens_metal_fused_tensor(runtime, token_ids, model)?;
    output.read_f32()
}

/// Apply tied embedding projection to final hidden states, returning `[seq_len, vocab_size]`.
pub fn qwen_mlx_tied_logits_reference(
    hidden: &[f32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    let seq_len = validate_model_hidden_input(hidden, model, "qwen_mlx_tied_logits_reference")?;
    validate_tied_embedding_shape(model, "qwen_mlx_tied_logits_reference")?;
    model
        .embed_tokens
        .matrix
        .linear_f32_reference(hidden, seq_len, None)
}

/// Apply tied embedding projection to final hidden states on Metal.
pub fn qwen_mlx_tied_logits_metal_fused(
    runtime: &MetalRuntime,
    hidden: &[f32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    let seq_len = validate_model_hidden_input(hidden, model, "qwen_mlx_tied_logits_metal_fused")?;
    let hidden_tensor =
        runtime.tensor_from_f32_slice([seq_len, model.config.text_config.hidden_size], hidden)?;
    let logits = qwen_mlx_tied_logits_metal_fused_tensor(runtime, &hidden_tensor, model)?;
    logits.read_f32()
}

/// Run model hidden states and tied logits with the reference path.
pub fn qwen_mlx_model_logits_reference(
    input: &[f32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    let hidden = qwen_mlx_model_hidden_reference(input, model)?;
    qwen_mlx_tied_logits_reference(&hidden, model)
}

/// Run model hidden states and tied logits on Metal.
pub fn qwen_mlx_model_logits_metal_fused(
    runtime: &MetalRuntime,
    input: &[f32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    let seq_len = validate_model_hidden_input(input, model, "qwen_mlx_model_logits_metal_fused")?;
    let input_tensor =
        runtime.tensor_from_f32_slice([seq_len, model.config.text_config.hidden_size], input)?;
    let hidden = qwen_mlx_model_hidden_metal_fused_tensor(runtime, input_tensor, model)?;
    let logits = qwen_mlx_tied_logits_metal_fused_tensor(runtime, &hidden, model)?;
    logits.read_f32()
}

/// Run token-id prefill through embeddings, model layers, final norm, and tied logits.
pub fn qwen_mlx_prefill_logits_reference(
    token_ids: &[u32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    let embeddings = qwen_mlx_embed_tokens_reference(token_ids, model)?;
    qwen_mlx_model_logits_reference(&embeddings, model)
}

/// Run token-id prefill through embeddings, model layers, final norm, and tied logits on Metal.
pub fn qwen_mlx_prefill_logits_metal_fused(
    runtime: &MetalRuntime,
    token_ids: &[u32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    let embeddings = qwen_mlx_embed_tokens_metal_fused_tensor(runtime, token_ids, model)?;
    let hidden = qwen_mlx_model_hidden_metal_fused_tensor(runtime, embeddings, model)?;
    let logits = qwen_mlx_tied_logits_metal_fused_tensor(runtime, &hidden, model)?;
    logits.read_f32()
}

/// Decode one token with a linear-attention-only model and return tied logits.
pub fn qwen_mlx_decode_logits_reference(
    token_id: u32,
    model: &QwenMlxModelWeights,
    cache: &mut QwenMlxLinearDecodeCache,
) -> Result<Vec<f32>> {
    validate_decode_cache_len(
        cache.layer_caches.len(),
        model,
        "qwen_mlx_decode_logits_reference",
    )?;
    let mut hidden = qwen_mlx_embed_tokens_reference(&[token_id], model)?;
    let linear_config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
    for (layer, layer_cache) in model.layers.iter().zip(cache.layer_caches.iter_mut()) {
        hidden = match layer {
            QwenMlxLayerWeights::LinearAttention(layer) => {
                qwen_linear_attention_transformer_block_decode_reference(
                    &hidden,
                    &layer.q4,
                    &layer.dense,
                    &linear_config,
                    layer_cache,
                )?
            }
            QwenMlxLayerWeights::FullAttention(_) => {
                return Err(RuntimeError::new(
                    "qwen_mlx_decode_logits_reference only supports linear_attention layers",
                )
                .into());
            }
        };
    }
    let hidden = qwen_rms_norm_reference(
        &hidden,
        &model.norm_weight,
        model.config.text_config.rms_norm_eps,
    )?;
    qwen_mlx_tied_logits_reference(&hidden, model)
}

/// Decode one token with a linear-attention-only model on Metal and return tied logits.
pub fn qwen_mlx_decode_logits_metal_fused<'rt>(
    runtime: &'rt MetalRuntime,
    token_id: u32,
    model: &QwenMlxModelWeights,
    cache: &mut QwenMlxLinearMetalDecodeCache<'rt>,
) -> Result<Vec<f32>> {
    validate_decode_cache_len(
        cache.layer_caches.len(),
        model,
        "qwen_mlx_decode_logits_metal_fused",
    )?;
    let mut hidden = qwen_mlx_embed_tokens_metal_fused_tensor(runtime, &[token_id], model)?;
    let linear_config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
    for (layer, layer_cache) in model.layers.iter().zip(cache.layer_caches.iter_mut()) {
        hidden = match layer {
            QwenMlxLayerWeights::LinearAttention(layer) => {
                qwen_linear_attention_transformer_block_decode_metal_cached_tensor_with_dims(
                    runtime,
                    hidden,
                    &layer.q4,
                    &layer.dense,
                    &linear_config,
                    layer_cache,
                )?
            }
            QwenMlxLayerWeights::FullAttention(_) => {
                return Err(RuntimeError::new(
                    "qwen_mlx_decode_logits_metal_fused only supports linear_attention layers",
                )
                .into());
            }
        };
    }
    let norm_weight = runtime.tensor_from_f32_slice(
        [model.config.text_config.hidden_size],
        &model.norm_weight.values,
    )?;
    let hidden =
        runtime.rms_norm_f32(&hidden, &norm_weight, model.config.text_config.rms_norm_eps)?;
    let logits = qwen_mlx_tied_logits_metal_fused_tensor(runtime, &hidden, model)?;
    logits.read_f32()
}

fn qwen_mlx_embed_tokens_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    token_ids: &[u32],
    model: &QwenMlxModelWeights,
) -> Result<Tensor<'rt>> {
    validate_tied_embedding_shape(model, "qwen_mlx_embed_tokens_metal_fused_tensor")?;
    validate_token_ids(token_ids, model, "qwen_mlx_embed_tokens_metal_fused_tensor")?;
    let embed_weight = runtime.upload_q4_affine(&model.embed_tokens.matrix)?;
    runtime.embedding_q4_fused(token_ids, &embed_weight)
}

fn qwen_mlx_model_hidden_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    input: Tensor<'rt>,
    model: &QwenMlxModelWeights,
) -> Result<Tensor<'rt>> {
    validate_model_layout(model, "qwen_mlx_model_hidden_metal_fused_tensor")?;
    validate_model_hidden_tensor(&input, model, "qwen_mlx_model_hidden_metal_fused_tensor")?;

    let full_config = QwenFullAttentionConfig::from_text_config(&model.config.text_config)?;
    let linear_config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
    let mut hidden = input;
    for layer in &model.layers {
        hidden = match layer {
            QwenMlxLayerWeights::FullAttention(layer) => {
                qwen_full_attention_transformer_block_metal_fused_tensor(
                    runtime,
                    hidden,
                    &layer.q4,
                    &layer.dense,
                    &full_config,
                )?
            }
            QwenMlxLayerWeights::LinearAttention(layer) => {
                qwen_linear_attention_transformer_block_metal_fused_tensor(
                    runtime,
                    hidden,
                    &layer.q4,
                    &layer.dense,
                    &linear_config,
                )?
            }
        };
    }

    let norm_weight = runtime.tensor_from_f32_slice(
        [model.config.text_config.hidden_size],
        &model.norm_weight.values,
    )?;
    runtime.rms_norm_f32(&hidden, &norm_weight, model.config.text_config.rms_norm_eps)
}

fn qwen_mlx_tied_logits_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    hidden: &Tensor<'rt>,
    model: &QwenMlxModelWeights,
) -> Result<Tensor<'rt>> {
    validate_model_hidden_tensor(hidden, model, "qwen_mlx_tied_logits_metal_fused_tensor")?;
    validate_tied_embedding_shape(model, "qwen_mlx_tied_logits_metal_fused_tensor")?;
    let embed_weight = runtime.upload_q4_affine(&model.embed_tokens.matrix)?;
    runtime.linear_q4_fused(hidden, &embed_weight, None)
}

fn validate_model_layout(model: &QwenMlxModelWeights, op: &str) -> Result<()> {
    let config = &model.config.text_config;
    if model.layers.len() != config.num_hidden_layers {
        return Err(RuntimeError::new(format!(
            "{op} layer count {} does not match config num_hidden_layers {}",
            model.layers.len(),
            config.num_hidden_layers
        ))
        .into());
    }
    if config.hidden_size == 0 || config.vocab_size == 0 {
        return Err(
            RuntimeError::new(format!("{op} hidden_size and vocab_size must be > 0")).into(),
        );
    }
    if model.norm_weight.metadata.shape.as_slice() != [config.hidden_size] {
        return Err(RuntimeError::new(format!(
            "{op} norm weight shape {:?} does not match hidden_size {}",
            model.norm_weight.metadata.shape, config.hidden_size
        ))
        .into());
    }
    if model.norm_weight.values.len() != config.hidden_size {
        return Err(RuntimeError::new(format!(
            "{op} norm weight count {} does not match hidden_size {}",
            model.norm_weight.values.len(),
            config.hidden_size
        ))
        .into());
    }
    validate_tied_embedding_shape(model, op)
}

fn validate_tied_embedding_shape(model: &QwenMlxModelWeights, op: &str) -> Result<()> {
    let config = &model.config.text_config;
    if model.embed_tokens.matrix.out_features() != config.vocab_size
        || model.embed_tokens.matrix.in_features() != config.hidden_size
    {
        return Err(RuntimeError::new(format!(
            "{op} embed_tokens shape [{},{}] does not match expected [{},{}]",
            model.embed_tokens.matrix.out_features(),
            model.embed_tokens.matrix.in_features(),
            config.vocab_size,
            config.hidden_size
        ))
        .into());
    }
    Ok(())
}

fn validate_model_hidden_input(
    input: &[f32],
    model: &QwenMlxModelWeights,
    op: &str,
) -> Result<usize> {
    let hidden_size = model.config.text_config.hidden_size;
    if hidden_size == 0 {
        return Err(RuntimeError::new(format!("{op} hidden_size must be > 0")).into());
    }
    if !input.len().is_multiple_of(hidden_size) {
        return Err(RuntimeError::new(format!(
            "{op} input count {} is not divisible by hidden_size {hidden_size}",
            input.len()
        ))
        .into());
    }
    let seq_len = input.len() / hidden_size;
    if seq_len == 0 {
        return Err(RuntimeError::new(format!("{op} seq_len must be > 0")).into());
    }
    Ok(seq_len)
}

fn validate_model_hidden_tensor(
    input: &Tensor<'_>,
    model: &QwenMlxModelWeights,
    op: &str,
) -> Result<()> {
    let expected_hidden = model.config.text_config.hidden_size;
    let dims = input.shape().dims();
    if dims.len() != 2 {
        return Err(RuntimeError::new(format!("{op} input must have rank 2, got {dims:?}")).into());
    }
    if dims[0] == 0 {
        return Err(RuntimeError::new(format!("{op} seq_len must be > 0")).into());
    }
    if dims[1] != expected_hidden {
        return Err(RuntimeError::new(format!(
            "{op} input hidden_size {} does not match expected {expected_hidden}",
            dims[1]
        ))
        .into());
    }
    Ok(())
}

fn validate_decode_cache_len(
    cache_len: usize,
    model: &QwenMlxModelWeights,
    op: &str,
) -> Result<()> {
    validate_model_layout(model, op)?;
    if cache_len != model.layers.len() {
        return Err(RuntimeError::new(format!(
            "{op} cache layer count {cache_len} does not match model layer count {}",
            model.layers.len()
        ))
        .into());
    }
    Ok(())
}

fn validate_token_ids(token_ids: &[u32], model: &QwenMlxModelWeights, op: &str) -> Result<()> {
    if token_ids.is_empty() {
        return Err(RuntimeError::new(format!("{op} token_ids must not be empty")).into());
    }
    let vocab_size = model.config.text_config.vocab_size;
    for token_id in token_ids {
        if (*token_id as usize) >= vocab_size {
            return Err(RuntimeError::new(format!(
                "{op} token id {token_id} is outside vocab_size {vocab_size}"
            ))
            .into());
        }
    }
    Ok(())
}
