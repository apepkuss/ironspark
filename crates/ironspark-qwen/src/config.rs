//! Qwen configuration boundary.

use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer};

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
#[derive(Clone, Debug, PartialEq)]
pub struct QwenTextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_hidden_layers: usize,
    pub partial_rotary_factor: f32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    pub layer_types: Vec<String>,
}

impl<'de> Deserialize<'de> for QwenTextConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = QwenTextConfigRaw::deserialize(deserializer)?;
        let partial_rotary_factor = raw
            .partial_rotary_factor
            .or_else(|| {
                raw.rope_parameters
                    .as_ref()
                    .and_then(|parameters| parameters.partial_rotary_factor)
            })
            .ok_or_else(|| D::Error::missing_field("partial_rotary_factor"))?;
        let rope_theta = raw
            .rope_theta
            .or_else(|| {
                raw.rope_parameters
                    .as_ref()
                    .and_then(|parameters| parameters.rope_theta)
            })
            .ok_or_else(|| D::Error::missing_field("rope_theta"))?;

        Ok(Self {
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            head_dim: raw.head_dim,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            linear_key_head_dim: raw.linear_key_head_dim,
            linear_value_head_dim: raw.linear_value_head_dim,
            linear_num_key_heads: raw.linear_num_key_heads,
            linear_num_value_heads: raw.linear_num_value_heads,
            linear_conv_kernel_dim: raw.linear_conv_kernel_dim,
            num_hidden_layers: raw.num_hidden_layers,
            partial_rotary_factor,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta,
            vocab_size: raw.vocab_size,
            layer_types: raw.layer_types,
        })
    }
}

#[derive(Debug, Deserialize)]
struct QwenTextConfigRaw {
    hidden_size: usize,
    intermediate_size: usize,
    head_dim: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_conv_kernel_dim: usize,
    num_hidden_layers: usize,
    partial_rotary_factor: Option<f32>,
    rms_norm_eps: f32,
    rope_theta: Option<f32>,
    vocab_size: usize,
    #[serde(default)]
    layer_types: Vec<String>,
    rope_parameters: Option<QwenRopeParameters>,
}

#[derive(Debug, Deserialize)]
struct QwenRopeParameters {
    partial_rotary_factor: Option<f32>,
    rope_theta: Option<f32>,
}
