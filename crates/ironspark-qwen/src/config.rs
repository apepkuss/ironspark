//! Qwen configuration boundary.

use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;
use serde::Deserialize;

/// Top-level config fields needed to validate MLX Qwen checkpoints.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct QwenMlxConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    pub model_type: String,
    pub quantization: QwenMlxQuantization,
    pub quantization_config: QwenMlxQuantization,
    pub text_config: QwenTextConfig,
}

impl QwenMlxConfig {
    pub fn from_json_str(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(|error| {
            RuntimeError::new(format!("failed to parse Qwen MLX config: {error}")).into()
        })
    }
}

/// MLX affine quantization settings used by q4 model weights.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct QwenMlxQuantization {
    pub group_size: usize,
    pub bits: usize,
    pub mode: String,
}

/// Text model shape fields needed before full model construction exists.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct QwenTextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub partial_rotary_factor: f32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
}
