//! Qwen model boundary.

use std::path::Path;

use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

use crate::config::QwenMlxConfig;
use crate::loader::{
    load_mlx_dense_tensor, load_mlx_dense_tensor_by_name_from_shards, load_mlx_q4_affine_tensor,
    load_mlx_q4_affine_tensor_by_name_from_shards,
    load_qwen_mlx_full_attention_layer_dense_weights,
    load_qwen_mlx_full_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_full_attention_layer_q4, load_qwen_mlx_full_attention_layer_q4_from_shards,
    load_qwen_mlx_linear_attention_layer_dense_weights,
    load_qwen_mlx_linear_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_linear_attention_layer_q4, load_qwen_mlx_linear_attention_layer_q4_from_shards,
    validate_mlx_dense_tensor, validate_mlx_q4_affine_triplet, LoadedMlxDenseTensor,
    LoadedMlxQ4AffineTensor, QwenMlxFullAttentionLayerDenseWeights,
    QwenMlxFullAttentionLayerQ4Weights, QwenMlxLinearAttentionLayerDenseWeights,
    QwenMlxLinearAttentionLayerQ4Weights, SafeTensorDType, SafeTensorsHeader, SafeTensorsShardSet,
};

const LANGUAGE_MODEL_PREFIX: &str = "language_model.model";

/// Qwen layer families encoded by the MLX checkpoint `layer_types` config.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QwenMlxLayerKind {
    LinearAttention,
    FullAttention,
}

/// Loaded q4 and dense weights for one Qwen full-attention layer.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenMlxFullAttentionLayerWeights {
    pub q4: QwenMlxFullAttentionLayerQ4Weights,
    pub dense: QwenMlxFullAttentionLayerDenseWeights,
}

/// Loaded q4 and dense weights for one Qwen linear-attention layer.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenMlxLinearAttentionLayerWeights {
    pub q4: QwenMlxLinearAttentionLayerQ4Weights,
    pub dense: QwenMlxLinearAttentionLayerDenseWeights,
}

/// Loaded weights for one Qwen layer.
#[derive(Clone, Debug, PartialEq)]
pub enum QwenMlxLayerWeights {
    FullAttention(Box<QwenMlxFullAttentionLayerWeights>),
    LinearAttention(Box<QwenMlxLinearAttentionLayerWeights>),
}

impl QwenMlxLayerWeights {
    pub fn kind(&self) -> QwenMlxLayerKind {
        match self {
            Self::FullAttention(_) => QwenMlxLayerKind::FullAttention,
            Self::LinearAttention(_) => QwenMlxLayerKind::LinearAttention,
        }
    }

    pub fn layer_index(&self) -> usize {
        match self {
            Self::FullAttention(layer) => layer.q4.layer_index,
            Self::LinearAttention(layer) => layer.q4.layer_index,
        }
    }
}

/// Loaded Qwen MLX text-model weights.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenMlxModelWeights {
    pub config: QwenMlxConfig,
    pub embed_tokens: LoadedMlxQ4AffineTensor,
    pub layers: Vec<QwenMlxLayerWeights>,
    pub norm_weight: LoadedMlxDenseTensor,
}

pub fn load_qwen_mlx_model_weights(
    safetensors_path: impl AsRef<Path>,
    config: QwenMlxConfig,
) -> Result<QwenMlxModelWeights> {
    validate_qwen_mlx_model_config(&config)?;
    let header = SafeTensorsHeader::from_safetensors_file(safetensors_path.as_ref())?;
    load_qwen_mlx_model_weights_from_header(safetensors_path, &header, config)
}

pub fn load_qwen_mlx_model_weights_from_header(
    safetensors_path: impl AsRef<Path>,
    header: &SafeTensorsHeader,
    config: QwenMlxConfig,
) -> Result<QwenMlxModelWeights> {
    validate_qwen_mlx_model_config(&config)?;
    let safetensors_path = safetensors_path.as_ref();
    let group_size = config.quantization.group_size;
    let bits = config.quantization.bits;
    let hidden_size = config.text_config.hidden_size;

    let embed_metadata = validate_mlx_q4_affine_triplet(
        header,
        &format!("{LANGUAGE_MODEL_PREFIX}.embed_tokens"),
        config.text_config.vocab_size,
        hidden_size,
        group_size,
        bits,
    )?;
    let embed_matrix =
        load_mlx_q4_affine_tensor(safetensors_path, header, &embed_metadata, group_size)?;
    let embed_tokens = LoadedMlxQ4AffineTensor {
        metadata: embed_metadata,
        matrix: embed_matrix,
    };

    let mut layers = Vec::with_capacity(config.text_config.num_hidden_layers);
    for (layer_index, layer_type) in config.text_config.layer_types.iter().enumerate() {
        let kind = parse_layer_kind(layer_type, layer_index)?;
        layers.push(load_layer_weights(
            safetensors_path,
            header,
            layer_index,
            kind,
            group_size,
            bits,
        )?);
    }

    let norm_name = format!("{LANGUAGE_MODEL_PREFIX}.norm.weight");
    let norm_metadata = validate_mlx_dense_tensor(header, &norm_name, SafeTensorDType::BF16)?;
    expect_dense_shape(&norm_metadata.shape, &[hidden_size], &norm_name)?;
    let norm_weight = load_mlx_dense_tensor(safetensors_path, header, &norm_metadata)?;

    Ok(QwenMlxModelWeights {
        config,
        embed_tokens,
        layers,
        norm_weight,
    })
}

pub fn load_qwen_mlx_model_weights_from_shard_index(
    index_path: impl AsRef<Path>,
    config: QwenMlxConfig,
) -> Result<QwenMlxModelWeights> {
    let shards = SafeTensorsShardSet::from_index_file(index_path)?;
    load_qwen_mlx_model_weights_from_shards(&shards, config)
}

pub fn load_qwen_mlx_model_weights_from_shards(
    shards: &SafeTensorsShardSet,
    config: QwenMlxConfig,
) -> Result<QwenMlxModelWeights> {
    validate_qwen_mlx_model_config(&config)?;
    let group_size = config.quantization.group_size;
    let bits = config.quantization.bits;
    let hidden_size = config.text_config.hidden_size;

    let embed_tokens = load_mlx_q4_affine_tensor_by_name_from_shards(
        shards,
        &format!("{LANGUAGE_MODEL_PREFIX}.embed_tokens"),
        group_size,
        bits,
    )?;
    if embed_tokens.matrix.out_features() != config.text_config.vocab_size
        || embed_tokens.matrix.in_features() != hidden_size
    {
        return Err(RuntimeError::new(format!(
            "embed_tokens shape [{},{}] does not match expected [{},{}]",
            embed_tokens.matrix.out_features(),
            embed_tokens.matrix.in_features(),
            config.text_config.vocab_size,
            hidden_size
        ))
        .into());
    }

    let mut layers = Vec::with_capacity(config.text_config.num_hidden_layers);
    for (layer_index, layer_type) in config.text_config.layer_types.iter().enumerate() {
        let kind = parse_layer_kind(layer_type, layer_index)?;
        layers.push(load_layer_weights_from_shards(
            shards,
            layer_index,
            kind,
            group_size,
            bits,
        )?);
    }

    let norm_name = format!("{LANGUAGE_MODEL_PREFIX}.norm.weight");
    let norm_weight =
        load_mlx_dense_tensor_by_name_from_shards(shards, &norm_name, SafeTensorDType::BF16)?;
    expect_dense_shape(&norm_weight.metadata.shape, &[hidden_size], &norm_name)?;

    Ok(QwenMlxModelWeights {
        config,
        embed_tokens,
        layers,
        norm_weight,
    })
}

fn validate_qwen_mlx_model_config(config: &QwenMlxConfig) -> Result<()> {
    if config.quantization != config.quantization_config {
        return Err(RuntimeError::new("quantization and quantization_config must match").into());
    }
    if config.quantization.bits != 4 {
        return Err(RuntimeError::new(format!(
            "expected q4 checkpoint, got bits={}",
            config.quantization.bits
        ))
        .into());
    }
    if config.quantization.group_size == 0 {
        return Err(RuntimeError::new("q4 group_size must be > 0").into());
    }
    if config.quantization.mode != "affine" {
        return Err(RuntimeError::new(format!(
            "expected affine quantization, got {}",
            config.quantization.mode
        ))
        .into());
    }
    if config.text_config.layer_types.len() != config.text_config.num_hidden_layers {
        return Err(RuntimeError::new(format!(
            "layer_types length {} does not match num_hidden_layers {}",
            config.text_config.layer_types.len(),
            config.text_config.num_hidden_layers
        ))
        .into());
    }
    for (layer_index, layer_type) in config.text_config.layer_types.iter().enumerate() {
        parse_layer_kind(layer_type, layer_index)?;
    }
    Ok(())
}

fn load_layer_weights(
    safetensors_path: &Path,
    header: &SafeTensorsHeader,
    layer_index: usize,
    kind: QwenMlxLayerKind,
    group_size: usize,
    bits: usize,
) -> Result<QwenMlxLayerWeights> {
    match kind {
        QwenMlxLayerKind::FullAttention => Ok(QwenMlxLayerWeights::FullAttention(Box::new(
            QwenMlxFullAttentionLayerWeights {
                q4: load_qwen_mlx_full_attention_layer_q4(
                    safetensors_path,
                    header,
                    layer_index,
                    group_size,
                    bits,
                )?,
                dense: load_qwen_mlx_full_attention_layer_dense_weights(
                    safetensors_path,
                    header,
                    layer_index,
                )?,
            },
        ))),
        QwenMlxLayerKind::LinearAttention => Ok(QwenMlxLayerWeights::LinearAttention(Box::new(
            QwenMlxLinearAttentionLayerWeights {
                q4: load_qwen_mlx_linear_attention_layer_q4(
                    safetensors_path,
                    header,
                    layer_index,
                    group_size,
                    bits,
                )?,
                dense: load_qwen_mlx_linear_attention_layer_dense_weights(
                    safetensors_path,
                    header,
                    layer_index,
                )?,
            },
        ))),
    }
}

fn load_layer_weights_from_shards(
    shards: &SafeTensorsShardSet,
    layer_index: usize,
    kind: QwenMlxLayerKind,
    group_size: usize,
    bits: usize,
) -> Result<QwenMlxLayerWeights> {
    match kind {
        QwenMlxLayerKind::FullAttention => Ok(QwenMlxLayerWeights::FullAttention(Box::new(
            QwenMlxFullAttentionLayerWeights {
                q4: load_qwen_mlx_full_attention_layer_q4_from_shards(
                    shards,
                    layer_index,
                    group_size,
                    bits,
                )?,
                dense: load_qwen_mlx_full_attention_layer_dense_weights_from_shards(
                    shards,
                    layer_index,
                )?,
            },
        ))),
        QwenMlxLayerKind::LinearAttention => Ok(QwenMlxLayerWeights::LinearAttention(Box::new(
            QwenMlxLinearAttentionLayerWeights {
                q4: load_qwen_mlx_linear_attention_layer_q4_from_shards(
                    shards,
                    layer_index,
                    group_size,
                    bits,
                )?,
                dense: load_qwen_mlx_linear_attention_layer_dense_weights_from_shards(
                    shards,
                    layer_index,
                )?,
            },
        ))),
    }
}

fn parse_layer_kind(layer_type: &str, layer_index: usize) -> Result<QwenMlxLayerKind> {
    match layer_type {
        "linear_attention" => Ok(QwenMlxLayerKind::LinearAttention),
        "full_attention" => Ok(QwenMlxLayerKind::FullAttention),
        _ => Err(RuntimeError::new(format!(
            "unsupported Qwen MLX layer type {layer_type} at index {layer_index}"
        ))
        .into()),
    }
}

fn expect_dense_shape(actual: &[usize], expected: &[usize], name: &str) -> Result<()> {
    if actual != expected {
        return Err(RuntimeError::new(format!(
            "safetensors tensor {name} shape {actual:?} does not match expected {expected:?}"
        ))
        .into());
    }
    Ok(())
}
