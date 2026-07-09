//! Qwen generation boundary.

use ironspark_runtime::backend::metal::{
    EmbeddingQ4F32Dispatch, EmbeddingQ4F32EncodeInputs, FullAttentionQ4F32BlockWeights,
    FullAttentionQ4F32CoreWeights, FullAttentionQ4F32DecodeEncodeInputs,
    FullAttentionQ4F32DecodeScratch, FullAttentionQ4F32Dispatch,
    FullAttentionQ4F32PrefillEncodeInputs, FullAttentionQ4F32PrefillProfileStep,
    FullAttentionQ4F32Scratch, GatedDeltaF32Dispatch, GatedDeltaStepF32Dispatch,
    GatedDeltaStepF32Inputs, GatedDeltaWithStateF32Inputs, LinearAttentionQ4F32BlockWeights,
    LinearAttentionQ4F32DecodeEncodeInputs, LinearAttentionQ4F32DecodeScratch,
    LinearAttentionQ4F32Dispatch, LinearAttentionQ4F32PrefillEncodeInputs,
    LinearAttentionQ4F32PrefillProfileStep, LinearAttentionQ4F32PrefillScratch,
    MetalQ4AffineMatrix, MetalQ4F16ConcatMatrix, MetalRuntime, RmsNormF32Input, RopeF32Dispatch,
};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::quant::Q4AffineMatrix;
use ironspark_runtime::tensor::Tensor;
use ironspark_runtime::Result;
use serde::{Deserialize, Serialize};

use crate::forward::{
    qwen_full_attention_transformer_block_metal_fused_tensor,
    qwen_full_attention_transformer_block_reference,
    qwen_linear_attention_transformer_block_decode_metal_cached_tensor_with_dims,
    qwen_linear_attention_transformer_block_decode_reference,
    qwen_linear_attention_transformer_block_metal_fused_tensor,
    qwen_linear_attention_transformer_block_reference, qwen_rms_norm_reference,
    QwenFullAttentionConfig, QwenLinearAttentionConfig,
};
use crate::kv_cache::{
    QwenFullAttentionMetalKvCache, QwenLinearAttentionCache, QwenLinearAttentionMetalCache,
};
use crate::model::{
    QwenMlxFullAttentionLayerWeights as QwenMlxFullAttentionCpuLayerWeights, QwenMlxLayerWeights,
    QwenMlxLinearAttentionLayerWeights as QwenMlxLinearAttentionCpuLayerWeights,
    QwenMlxModelWeights,
};

const LOW_MEMORY_PREFILL_MIN_TOKENS: usize = 32 * 1024;
const LOW_MEMORY_PREFILL_GROUP_MAX_LAYERS: usize = 4;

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

    pub fn seq_len(&self) -> usize {
        self.layer_caches.first().map_or(0, |cache| cache.seq_len())
    }
}

/// Stateful Metal runtime session for a loaded Qwen MLX checkpoint.
///
/// The session owns generation-time state that must persist across token calls.
/// Full-attention layers keep device-resident KV caches, and linear-attention
/// layers keep device-resident recurrent and convolution caches. `prefill_logits`
/// advances the same per-layer cache stack that later `decode_logits` continues
/// from.
pub struct QwenMlxMetalSession<'rt, 'model> {
    runtime: &'rt MetalRuntime,
    model: &'model QwenMlxModelWeights,
    max_seq_len: usize,
    decoded_len: usize,
    weights: QwenMlxMetalSessionWeights<'rt>,
    layer_caches: Vec<QwenMlxMetalSessionLayerCache<'rt>>,
    full_attention_prefill_scratch: Vec<Option<FullAttentionQ4F32Scratch<'rt>>>,
    prefill_scratch: Option<QwenMlxMetalPrefillScratch<'rt>>,
    decode_scratch: Option<QwenMlxMetalDecodeScratch<'rt>>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct QwenMlxMetalSessionAllocationReport {
    pub model_weights_bytes: usize,
    pub full_kv_cache_bytes: usize,
    pub linear_state_cache_bytes: usize,
    pub prefill_scratch_bytes: usize,
    pub decode_scratch_bytes: usize,
}

impl QwenMlxMetalSessionAllocationReport {
    pub fn total_bytes(&self) -> usize {
        self.model_weights_bytes
            + self.full_kv_cache_bytes
            + self.linear_state_cache_bytes
            + self.prefill_scratch_bytes
            + self.decode_scratch_bytes
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct QwenMlxLinearAttentionPrefillProfile {
    pub layer_index: usize,
    pub seq_len: usize,
    pub steps: Vec<LinearAttentionQ4F32PrefillProfileStep>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QwenMlxFullAttentionPrefillProfile {
    pub layer_index: usize,
    pub seq_len: usize,
    pub steps: Vec<FullAttentionQ4F32PrefillProfileStep>,
}

struct QwenMlxMetalSessionWeights<'rt> {
    embed_tokens: MetalQ4AffineMatrix<'rt>,
    norm_weight: Tensor<'rt>,
    layers: Vec<QwenMlxMetalSessionLayerWeights<'rt>>,
}

enum QwenMlxMetalSessionLayerWeights<'rt> {
    FullAttention(Box<QwenMlxMetalFullAttentionLayerWeights<'rt>>),
    LinearAttention(Box<QwenMlxMetalLinearAttentionLayerWeights<'rt>>),
}

struct QwenMlxMetalFullAttentionLayerWeights<'rt> {
    q_proj: MetalQ4AffineMatrix<'rt>,
    k_proj: MetalQ4AffineMatrix<'rt>,
    v_proj: MetalQ4AffineMatrix<'rt>,
    qkv_proj: Option<MetalQ4F16ConcatMatrix<'rt>>,
    o_proj: MetalQ4AffineMatrix<'rt>,
    mlp: QwenMlxMetalMlpWeights<'rt>,
    input_layernorm_weight: Tensor<'rt>,
    post_attention_layernorm_weight: Tensor<'rt>,
    q_norm_weight: Tensor<'rt>,
    k_norm_weight: Tensor<'rt>,
}

struct QwenMlxMetalLinearAttentionLayerWeights<'rt> {
    in_proj_qkv: MetalQ4AffineMatrix<'rt>,
    in_proj_z: MetalQ4AffineMatrix<'rt>,
    in_proj_a: MetalQ4AffineMatrix<'rt>,
    in_proj_b: MetalQ4AffineMatrix<'rt>,
    in_proj_concat: Option<MetalQ4F16ConcatMatrix<'rt>>,
    out_proj: MetalQ4AffineMatrix<'rt>,
    mlp: QwenMlxMetalMlpWeights<'rt>,
    input_layernorm_weight: Tensor<'rt>,
    post_attention_layernorm_weight: Tensor<'rt>,
    a_log: Tensor<'rt>,
    conv1d_weight: Tensor<'rt>,
    dt_bias: Tensor<'rt>,
    linear_attn_norm_weight: Tensor<'rt>,
    q_norm_weight: Tensor<'rt>,
    k_norm_weight: Tensor<'rt>,
}

struct QwenMlxMetalMlpWeights<'rt> {
    gate_proj: MetalQ4AffineMatrix<'rt>,
    up_proj: MetalQ4AffineMatrix<'rt>,
    gate_up_proj: Option<MetalQ4F16ConcatMatrix<'rt>>,
    down_proj: MetalQ4AffineMatrix<'rt>,
}

struct QwenMlxLinearAttentionInputProjections<'rt> {
    qkv: Tensor<'rt>,
    z: Tensor<'rt>,
    a: Tensor<'rt>,
    b: Tensor<'rt>,
}

struct QwenMlxFullAttentionInputProjections<'rt> {
    q_and_gate: Tensor<'rt>,
    k: Tensor<'rt>,
    v: Tensor<'rt>,
}

enum QwenMlxMetalSessionLayerCache<'rt> {
    FullAttention(QwenFullAttentionMetalKvCache<'rt>),
    LinearAttention(QwenLinearAttentionMetalCache<'rt>),
}

struct QwenMlxMetalPrefillScratch<'rt> {
    seq_len: usize,
    hidden_a: Tensor<'rt>,
    hidden_b: Tensor<'rt>,
    full_attention: Option<FullAttentionQ4F32Scratch<'rt>>,
    linear_attention: Option<LinearAttentionQ4F32PrefillScratch<'rt>>,
}

struct QwenMlxMetalDecodeScratch<'rt> {
    hidden_a: Tensor<'rt>,
    hidden_b: Tensor<'rt>,
    full_attention: Option<FullAttentionQ4F32DecodeScratch<'rt>>,
    linear_attention: Option<LinearAttentionQ4F32DecodeScratch<'rt>>,
}

struct QwenMlxMetalPrefillLayerState<'state, 'rt> {
    cache: &'state mut QwenMlxMetalSessionLayerCache<'rt>,
    full_attention_scratch: &'state mut Option<FullAttentionQ4F32Scratch<'rt>>,
}

#[derive(Clone, Copy)]
struct QwenMlxMetalSessionWeightUploadPolicy {
    upload_q4_affine_values: bool,
    upload_f16_affine_cache: bool,
    upload_full_attention_concat: bool,
    upload_linear_attention_concat: bool,
    upload_mlp_concat: bool,
}

impl QwenMlxMetalSessionWeightUploadPolicy {
    fn prefill_fast() -> Self {
        Self {
            upload_q4_affine_values: true,
            upload_f16_affine_cache: true,
            upload_full_attention_concat: false,
            upload_linear_attention_concat: false,
            upload_mlp_concat: false,
        }
    }

    fn full_attention_prefill_fast() -> Self {
        Self {
            upload_q4_affine_values: true,
            upload_f16_affine_cache: true,
            upload_full_attention_concat: true,
            upload_linear_attention_concat: false,
            upload_mlp_concat: true,
        }
    }

    fn q4_only() -> Self {
        Self {
            upload_q4_affine_values: true,
            upload_f16_affine_cache: false,
            upload_full_attention_concat: false,
            upload_linear_attention_concat: false,
            upload_mlp_concat: false,
        }
    }

    fn temporary_prefill_fast() -> Self {
        Self {
            upload_q4_affine_values: false,
            upload_f16_affine_cache: true,
            upload_full_attention_concat: false,
            upload_linear_attention_concat: true,
            upload_mlp_concat: true,
        }
    }

    fn temporary_full_attention_prefill_fast() -> Self {
        Self {
            upload_q4_affine_values: false,
            upload_f16_affine_cache: true,
            upload_full_attention_concat: true,
            upload_linear_attention_concat: false,
            upload_mlp_concat: true,
        }
    }

    fn affine_for_max_seq_len(max_seq_len: usize) -> Self {
        if qwen_mlx_session_low_memory_prefill_enabled(max_seq_len) {
            Self::q4_only()
        } else {
            Self::prefill_fast()
        }
    }

    fn full_attention_for_max_seq_len(max_seq_len: usize) -> Self {
        if qwen_mlx_session_low_memory_prefill_enabled(max_seq_len) {
            Self::q4_only()
        } else {
            Self::full_attention_prefill_fast()
        }
    }
}

impl<'rt> QwenMlxMetalSessionWeights<'rt> {
    fn byte_len(&self) -> usize {
        self.embed_tokens.byte_len()
            + self.norm_weight.byte_len()
            + self
                .layers
                .iter()
                .map(QwenMlxMetalSessionLayerWeights::byte_len)
                .sum::<usize>()
    }
}

impl<'rt> QwenMlxMetalSessionLayerWeights<'rt> {
    fn byte_len(&self) -> usize {
        match self {
            Self::FullAttention(weights) => weights.byte_len(),
            Self::LinearAttention(weights) => weights.byte_len(),
        }
    }
}

impl<'rt> QwenMlxMetalFullAttentionLayerWeights<'rt> {
    fn byte_len(&self) -> usize {
        self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.qkv_proj.as_ref().map_or(0, |weight| weight.byte_len())
            + self.o_proj.byte_len()
            + self.mlp.byte_len()
            + self.input_layernorm_weight.byte_len()
            + self.post_attention_layernorm_weight.byte_len()
            + self.q_norm_weight.byte_len()
            + self.k_norm_weight.byte_len()
    }
}

impl<'rt> QwenMlxMetalLinearAttentionLayerWeights<'rt> {
    fn byte_len(&self) -> usize {
        self.in_proj_qkv.byte_len()
            + self.in_proj_z.byte_len()
            + self.in_proj_a.byte_len()
            + self.in_proj_b.byte_len()
            + self
                .in_proj_concat
                .as_ref()
                .map_or(0, |weight| weight.byte_len())
            + self.out_proj.byte_len()
            + self.mlp.byte_len()
            + self.input_layernorm_weight.byte_len()
            + self.post_attention_layernorm_weight.byte_len()
            + self.a_log.byte_len()
            + self.conv1d_weight.byte_len()
            + self.dt_bias.byte_len()
            + self.linear_attn_norm_weight.byte_len()
            + self.q_norm_weight.byte_len()
            + self.k_norm_weight.byte_len()
    }
}

impl<'rt> QwenMlxMetalFullAttentionLayerWeights<'rt> {
    fn upload(
        runtime: &'rt MetalRuntime,
        layer: &QwenMlxFullAttentionCpuLayerWeights,
        config: &QwenFullAttentionConfig,
        policy: QwenMlxMetalSessionWeightUploadPolicy,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: upload_session_q4_affine(runtime, &layer.q4.q_proj.matrix, policy)?,
            k_proj: upload_session_q4_affine(runtime, &layer.q4.k_proj.matrix, policy)?,
            v_proj: upload_session_q4_affine(runtime, &layer.q4.v_proj.matrix, policy)?,
            qkv_proj: if policy.upload_full_attention_concat {
                Some(runtime.upload_q4_f16_concat(&[
                    &layer.q4.q_proj.matrix,
                    &layer.q4.k_proj.matrix,
                    &layer.q4.v_proj.matrix,
                ])?)
            } else {
                None
            },
            o_proj: upload_session_q4_affine(runtime, &layer.q4.o_proj.matrix, policy)?,
            mlp: QwenMlxMetalMlpWeights::upload(
                runtime,
                &layer.q4.mlp,
                policy.upload_mlp_concat,
                policy,
            )?,
            input_layernorm_weight: runtime.tensor_from_f32_slice(
                [config.hidden_size],
                &layer.dense.input_layernorm_weight.values,
            )?,
            post_attention_layernorm_weight: runtime.tensor_from_f32_slice(
                [config.hidden_size],
                &layer.dense.post_attention_layernorm_weight.values,
            )?,
            q_norm_weight: runtime
                .tensor_from_f32_slice([config.head_dim], &layer.dense.q_norm_weight.values)?,
            k_norm_weight: runtime
                .tensor_from_f32_slice([config.head_dim], &layer.dense.k_norm_weight.values)?,
        })
    }
}

impl<'rt> QwenMlxMetalLinearAttentionLayerWeights<'rt> {
    fn upload(
        runtime: &'rt MetalRuntime,
        layer: &QwenMlxLinearAttentionCpuLayerWeights,
        config: &QwenLinearAttentionConfig,
        policy: QwenMlxMetalSessionWeightUploadPolicy,
    ) -> Result<Self> {
        let inv_scale = (config.key_head_dim as f32).sqrt().recip();
        Ok(Self {
            in_proj_qkv: upload_session_q4_affine(runtime, &layer.q4.in_proj_qkv.matrix, policy)?,
            in_proj_z: upload_session_q4_affine(runtime, &layer.q4.in_proj_z.matrix, policy)?,
            in_proj_a: upload_session_q4_affine(runtime, &layer.q4.in_proj_a.matrix, policy)?,
            in_proj_b: upload_session_q4_affine(runtime, &layer.q4.in_proj_b.matrix, policy)?,
            in_proj_concat: if policy.upload_linear_attention_concat {
                Some(runtime.upload_q4_f16_concat(&[
                    &layer.q4.in_proj_qkv.matrix,
                    &layer.q4.in_proj_z.matrix,
                    &layer.q4.in_proj_a.matrix,
                    &layer.q4.in_proj_b.matrix,
                ])?)
            } else {
                None
            },
            out_proj: upload_session_q4_affine(runtime, &layer.q4.out_proj.matrix, policy)?,
            mlp: QwenMlxMetalMlpWeights::upload(
                runtime,
                &layer.q4.mlp,
                policy.upload_mlp_concat,
                policy,
            )?,
            input_layernorm_weight: runtime.tensor_from_f32_slice(
                [config.hidden_size],
                &layer.dense.input_layernorm_weight.values,
            )?,
            post_attention_layernorm_weight: runtime.tensor_from_f32_slice(
                [config.hidden_size],
                &layer.dense.post_attention_layernorm_weight.values,
            )?,
            a_log: runtime
                .tensor_from_f32_slice([config.num_value_heads], &layer.dense.a_log.values)?,
            conv1d_weight: runtime.tensor_from_f32_slice(
                [config.qkv_features, config.conv_kernel_dim, 1],
                &layer.dense.conv1d_weight.values,
            )?,
            dt_bias: runtime
                .tensor_from_f32_slice([config.num_value_heads], &layer.dense.dt_bias.values)?,
            linear_attn_norm_weight: runtime.tensor_from_f32_slice(
                [config.value_head_dim],
                &layer.dense.linear_attn_norm_weight.values,
            )?,
            q_norm_weight: runtime.tensor_from_f32_slice(
                [config.key_head_dim],
                &vec![inv_scale * inv_scale; config.key_head_dim],
            )?,
            k_norm_weight: runtime.tensor_from_f32_slice(
                [config.key_head_dim],
                &vec![inv_scale; config.key_head_dim],
            )?,
        })
    }
}

impl<'rt> QwenMlxMetalMlpWeights<'rt> {
    fn byte_len(&self) -> usize {
        self.gate_proj.byte_len()
            + self.up_proj.byte_len()
            + self
                .gate_up_proj
                .as_ref()
                .map_or(0, |weight| weight.byte_len())
            + self.down_proj.byte_len()
    }
}

impl<'rt> QwenMlxMetalPrefillScratch<'rt> {
    fn byte_len(&self) -> usize {
        self.hidden_a.byte_len()
            + self.hidden_b.byte_len()
            + self
                .full_attention
                .as_ref()
                .map_or(0, FullAttentionQ4F32Scratch::byte_len)
            + self
                .linear_attention
                .as_ref()
                .map_or(0, LinearAttentionQ4F32PrefillScratch::byte_len)
    }
}

impl<'rt> QwenMlxMetalDecodeScratch<'rt> {
    fn byte_len(&self) -> usize {
        self.hidden_a.byte_len()
            + self.hidden_b.byte_len()
            + self
                .full_attention
                .as_ref()
                .map_or(0, FullAttentionQ4F32DecodeScratch::byte_len)
            + self
                .linear_attention
                .as_ref()
                .map_or(0, LinearAttentionQ4F32DecodeScratch::byte_len)
    }
}

impl<'rt> QwenMlxMetalSessionWeights<'rt> {
    fn upload(
        runtime: &'rt MetalRuntime,
        model: &QwenMlxModelWeights,
        max_seq_len: usize,
    ) -> Result<Self> {
        let full_config = QwenFullAttentionConfig::from_text_config(&model.config.text_config)?;
        let linear_config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
        let affine_policy =
            QwenMlxMetalSessionWeightUploadPolicy::affine_for_max_seq_len(max_seq_len);
        let full_attention_policy =
            QwenMlxMetalSessionWeightUploadPolicy::full_attention_for_max_seq_len(max_seq_len);
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            layers.push(match layer {
                QwenMlxLayerWeights::FullAttention(layer) => {
                    QwenMlxMetalSessionLayerWeights::FullAttention(Box::new(
                        QwenMlxMetalFullAttentionLayerWeights::upload(
                            runtime,
                            layer,
                            &full_config,
                            full_attention_policy,
                        )?,
                    ))
                }
                QwenMlxLayerWeights::LinearAttention(layer) => {
                    QwenMlxMetalSessionLayerWeights::LinearAttention(Box::new(
                        QwenMlxMetalLinearAttentionLayerWeights::upload(
                            runtime,
                            layer,
                            &linear_config,
                            affine_policy,
                        )?,
                    ))
                }
            });
        }

        Ok(Self {
            embed_tokens: upload_session_q4_affine(
                runtime,
                &model.embed_tokens.matrix,
                affine_policy,
            )?,
            norm_weight: runtime.tensor_from_f32_slice(
                [model.config.text_config.hidden_size],
                &model.norm_weight.values,
            )?,
            layers,
        })
    }
}

impl<'rt> QwenMlxMetalMlpWeights<'rt> {
    fn upload(
        runtime: &'rt MetalRuntime,
        mlp: &crate::loader::QwenMlxMlpQ4Weights,
        upload_gate_up: bool,
        policy: QwenMlxMetalSessionWeightUploadPolicy,
    ) -> Result<Self> {
        let gate_up_proj = if upload_gate_up {
            Some(runtime.upload_q4_f16_concat(&[&mlp.gate_proj.matrix, &mlp.up_proj.matrix])?)
        } else {
            None
        };
        Ok(Self {
            gate_proj: upload_session_q4_affine(runtime, &mlp.gate_proj.matrix, policy)?,
            up_proj: upload_session_q4_affine(runtime, &mlp.up_proj.matrix, policy)?,
            gate_up_proj,
            down_proj: upload_session_q4_affine(runtime, &mlp.down_proj.matrix, policy)?,
        })
    }
}

fn upload_session_q4_affine<'rt>(
    runtime: &'rt MetalRuntime,
    weight: &Q4AffineMatrix,
    policy: QwenMlxMetalSessionWeightUploadPolicy,
) -> Result<MetalQ4AffineMatrix<'rt>> {
    match (
        policy.upload_q4_affine_values,
        policy.upload_f16_affine_cache,
    ) {
        (true, true) => runtime.upload_q4_affine(weight),
        (true, false) => runtime.upload_q4_affine_q4_only(weight),
        (false, true) => runtime.upload_q4_affine_f16_only(weight),
        (false, false) => Err(RuntimeError::new(
            "QwenMlxMetalSession q4 affine upload policy must keep q4 values or f16 cache",
        )
        .into()),
    }
}

impl<'rt> QwenMlxMetalFullAttentionLayerWeights<'rt> {
    fn core_weights(&self) -> FullAttentionQ4F32CoreWeights<'_, 'rt> {
        FullAttentionQ4F32CoreWeights {
            q_proj: &self.q_proj,
            k_proj: &self.k_proj,
            v_proj: &self.v_proj,
            qkv_proj: self.qkv_proj.as_ref(),
            o_proj: &self.o_proj,
            input_layernorm_weight: &self.input_layernorm_weight,
            q_norm_weight: &self.q_norm_weight,
            k_norm_weight: &self.k_norm_weight,
        }
    }

    fn block_weights(&self) -> FullAttentionQ4F32BlockWeights<'_, 'rt> {
        FullAttentionQ4F32BlockWeights {
            core: self.core_weights(),
            post_attention_layernorm_weight: &self.post_attention_layernorm_weight,
            mlp_gate_proj: &self.mlp.gate_proj,
            mlp_up_proj: &self.mlp.up_proj,
            mlp_gate_up_proj: self.mlp.gate_up_proj.as_ref(),
            mlp_down_proj: &self.mlp.down_proj,
        }
    }
}

impl<'rt> QwenMlxMetalLinearAttentionLayerWeights<'rt> {
    fn block_weights(&self) -> LinearAttentionQ4F32BlockWeights<'_, 'rt> {
        LinearAttentionQ4F32BlockWeights {
            in_proj_qkv: &self.in_proj_qkv,
            in_proj_z: &self.in_proj_z,
            in_proj_a: &self.in_proj_a,
            in_proj_b: &self.in_proj_b,
            in_proj_concat: self.in_proj_concat.as_ref(),
            out_proj: &self.out_proj,
            mlp_gate_proj: &self.mlp.gate_proj,
            mlp_up_proj: &self.mlp.up_proj,
            mlp_gate_up_proj: self.mlp.gate_up_proj.as_ref(),
            mlp_down_proj: &self.mlp.down_proj,
            input_layernorm_weight: &self.input_layernorm_weight,
            post_attention_layernorm_weight: &self.post_attention_layernorm_weight,
            a_log: &self.a_log,
            conv1d_weight: &self.conv1d_weight,
            dt_bias: &self.dt_bias,
            linear_attn_norm_weight: &self.linear_attn_norm_weight,
            q_norm_weight: &self.q_norm_weight,
            k_norm_weight: &self.k_norm_weight,
        }
    }
}

impl<'rt, 'model> QwenMlxMetalSession<'rt, 'model> {
    pub fn new(
        runtime: &'rt MetalRuntime,
        model: &'model QwenMlxModelWeights,
        max_seq_len: usize,
    ) -> Result<Self> {
        validate_model_layout(model, "QwenMlxMetalSession::new")?;
        if max_seq_len == 0 {
            return Err(
                RuntimeError::new("QwenMlxMetalSession::new max_seq_len must be > 0").into(),
            );
        }
        let weights = QwenMlxMetalSessionWeights::upload(runtime, model, max_seq_len)?;
        let layer_caches = create_session_layer_caches(runtime, model, max_seq_len)?;
        let full_attention_prefill_scratch = std::iter::repeat_with(|| None)
            .take(model.layers.len())
            .collect();
        let decode_scratch = create_session_decode_scratch(runtime, model, &weights)?;

        Ok(Self {
            runtime,
            model,
            max_seq_len,
            decoded_len: 0,
            weights,
            layer_caches,
            full_attention_prefill_scratch,
            prefill_scratch: None,
            decode_scratch,
        })
    }

    /// Reset all decode-time state owned by the session.
    pub fn reset_decode_cache(&mut self) -> Result<()> {
        for cache in &mut self.layer_caches {
            match cache {
                QwenMlxMetalSessionLayerCache::FullAttention(cache) => cache.reset(),
                QwenMlxMetalSessionLayerCache::LinearAttention(cache) => cache.reset(),
            }
        }
        self.decoded_len = 0;
        Ok(())
    }

    /// Number of tokens currently represented by the session decode cache.
    pub fn decoded_len(&self) -> usize {
        self.decoded_len
    }

    pub fn allocation_report(&self) -> QwenMlxMetalSessionAllocationReport {
        let mut report = QwenMlxMetalSessionAllocationReport {
            model_weights_bytes: self.weights.byte_len(),
            ..QwenMlxMetalSessionAllocationReport::default()
        };
        for cache in &self.layer_caches {
            match cache {
                QwenMlxMetalSessionLayerCache::FullAttention(cache) => {
                    report.full_kv_cache_bytes += cache.byte_len();
                }
                QwenMlxMetalSessionLayerCache::LinearAttention(cache) => {
                    report.linear_state_cache_bytes += cache.byte_len();
                }
            }
        }
        report.prefill_scratch_bytes += self
            .full_attention_prefill_scratch
            .iter()
            .flatten()
            .map(FullAttentionQ4F32Scratch::byte_len)
            .sum::<usize>();
        if let Some(scratch) = &self.prefill_scratch {
            report.prefill_scratch_bytes += scratch.byte_len();
        }
        if let Some(scratch) = &self.decode_scratch {
            report.decode_scratch_bytes += scratch.byte_len();
        }
        report
    }

    pub fn release_prefill_scratch(&mut self) -> usize {
        let released_bytes = self.allocation_report().prefill_scratch_bytes;
        for scratch in &mut self.full_attention_prefill_scratch {
            *scratch = None;
        }
        self.prefill_scratch = None;
        released_bytes
    }

    /// Profile the first transformer layer when it is a linear-attention prefill block.
    pub fn profile_initial_linear_attention_prefill(
        &mut self,
        token_ids: &[u32],
    ) -> Result<QwenMlxLinearAttentionPrefillProfile> {
        validate_token_ids(
            token_ids,
            self.model,
            "QwenMlxMetalSession::profile_initial_linear_attention_prefill",
        )?;
        if token_ids.len() > self.max_seq_len {
            return Err(RuntimeError::new(format!(
                "QwenMlxMetalSession::profile_initial_linear_attention_prefill token count {} exceeds max_seq_len {}",
                token_ids.len(),
                self.max_seq_len
            ))
            .into());
        }
        validate_session_layer_stack(
            self.model.layers.len(),
            self.weights.layers.len(),
            self.layer_caches.len(),
            "QwenMlxMetalSession::profile_initial_linear_attention_prefill",
        )?;
        self.reset_decode_cache()?;
        let seq_len = token_ids.len();
        let hidden_size = self.model.config.text_config.hidden_size;
        let token_buffer = self.runtime.buffer_from_u32_slice(token_ids)?;
        let input = self.runtime.empty_f32([seq_len, hidden_size])?;
        let mut commands = self.runtime.begin_commands()?;
        self.runtime.encode_embedding_q4_f32_tensor(
            &mut commands,
            EmbeddingQ4F32EncodeInputs {
                token_ids: &token_buffer,
                weight: &self.weights.embed_tokens,
                output: &input,
                dispatch: EmbeddingQ4F32Dispatch {
                    token_count: seq_len,
                    vocab_size: self.model.config.text_config.vocab_size,
                    hidden_size,
                    group_size: self.weights.embed_tokens.group_size(),
                    groups_per_row: self.weights.embed_tokens.groups_per_row(),
                },
            },
        )?;
        commands.commit_and_wait()?;

        let layer_index = 0;
        let model_layer = self.model.layers.first().ok_or_else(|| {
            RuntimeError::new("QwenMlxMetalSession profile requires at least one layer")
        })?;
        let QwenMlxLayerWeights::LinearAttention(layer) = model_layer else {
            return Err(RuntimeError::new(
                "QwenMlxMetalSession profile requires layer 0 to be linear_attention",
            )
            .into());
        };
        let QwenMlxMetalSessionLayerCache::LinearAttention(cache) =
            &mut self.layer_caches[layer_index]
        else {
            return Err(RuntimeError::new(
                "QwenMlxMetalSession profile layer 0 cache is not linear_attention",
            )
            .into());
        };
        let linear_config =
            QwenLinearAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let temporary_policy = QwenMlxMetalSessionWeightUploadPolicy::temporary_prefill_fast();
        let weights = QwenMlxMetalLinearAttentionLayerWeights::upload(
            self.runtime,
            layer,
            &linear_config,
            temporary_policy,
        )?;
        let dispatch = linear_attention_q4_dispatch(&linear_config);
        let scratch = self.runtime.linear_attention_q4_prefill_scratch(
            &input,
            weights.block_weights(),
            cache.recurrent_state(),
            cache.conv_history(),
            dispatch,
        )?;
        let output = self.runtime.empty_f32([seq_len, hidden_size])?;
        let profile = self
            .runtime
            .profile_linear_attention_q4_block_prefill_fused_with_scratch_and_state(
                LinearAttentionQ4F32PrefillEncodeInputs {
                    input: &input,
                    output: &output,
                    weights: weights.block_weights(),
                    recurrent_state: cache.recurrent_state(),
                    conv_history: cache.conv_history(),
                    dispatch,
                    scratch: &scratch,
                },
            )?;
        cache.mark_prefilled(seq_len);
        Ok(QwenMlxLinearAttentionPrefillProfile {
            layer_index,
            seq_len,
            steps: profile.steps,
        })
    }

    /// Profile the first full-attention prefill block after running preceding layers.
    pub fn profile_first_full_attention_prefill(
        &mut self,
        token_ids: &[u32],
    ) -> Result<QwenMlxFullAttentionPrefillProfile> {
        validate_token_ids(
            token_ids,
            self.model,
            "QwenMlxMetalSession::profile_first_full_attention_prefill",
        )?;
        if token_ids.len() > self.max_seq_len {
            return Err(RuntimeError::new(format!(
                "QwenMlxMetalSession::profile_first_full_attention_prefill token count {} exceeds max_seq_len {}",
                token_ids.len(),
                self.max_seq_len
            ))
            .into());
        }
        validate_session_layer_stack(
            self.model.layers.len(),
            self.weights.layers.len(),
            self.layer_caches.len(),
            "QwenMlxMetalSession::profile_first_full_attention_prefill",
        )?;
        self.reset_decode_cache()?;
        let seq_len = token_ids.len();
        let hidden_size = self.model.config.text_config.hidden_size;
        let token_buffer = self.runtime.buffer_from_u32_slice(token_ids)?;
        let mut hidden = self.runtime.empty_f32([seq_len, hidden_size])?;
        let mut commands = self.runtime.begin_commands()?;
        self.runtime.encode_embedding_q4_f32_tensor(
            &mut commands,
            EmbeddingQ4F32EncodeInputs {
                token_ids: &token_buffer,
                weight: &self.weights.embed_tokens,
                output: &hidden,
                dispatch: EmbeddingQ4F32Dispatch {
                    token_count: seq_len,
                    vocab_size: self.model.config.text_config.vocab_size,
                    hidden_size,
                    group_size: self.weights.embed_tokens.group_size(),
                    groups_per_row: self.weights.embed_tokens.groups_per_row(),
                },
            },
        )?;
        commands.commit_and_wait()?;

        let full_config =
            QwenFullAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let linear_config =
            QwenLinearAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let linear_policy = QwenMlxMetalSessionWeightUploadPolicy::temporary_prefill_fast();
        let full_policy =
            QwenMlxMetalSessionWeightUploadPolicy::temporary_full_attention_prefill_fast();

        for layer_index in 0..self.model.layers.len() {
            match &self.model.layers[layer_index] {
                QwenMlxLayerWeights::LinearAttention(layer) => {
                    let QwenMlxMetalSessionLayerCache::LinearAttention(cache) =
                        &mut self.layer_caches[layer_index]
                    else {
                        return Err(RuntimeError::new(
                            "QwenMlxMetalSession profile linear layer cache mismatch",
                        )
                        .into());
                    };
                    let weights = QwenMlxMetalLinearAttentionLayerWeights::upload(
                        self.runtime,
                        layer,
                        &linear_config,
                        linear_policy,
                    )?;
                    hidden = qwen_mlx_session_linear_attention_block_prefill(
                        self.runtime,
                        hidden,
                        &weights,
                        cache,
                        &linear_config,
                    )?;
                }
                QwenMlxLayerWeights::FullAttention(layer) => {
                    let QwenMlxMetalSessionLayerCache::FullAttention(cache) =
                        &mut self.layer_caches[layer_index]
                    else {
                        return Err(RuntimeError::new(
                            "QwenMlxMetalSession profile full layer cache mismatch",
                        )
                        .into());
                    };
                    let weights = QwenMlxMetalFullAttentionLayerWeights::upload(
                        self.runtime,
                        layer,
                        &full_config,
                        full_policy,
                    )?;
                    let dispatch = full_attention_q4_dispatch(&full_config);
                    let scratch = self.runtime.full_attention_q4_scratch(
                        &hidden,
                        weights.block_weights(),
                        dispatch,
                    )?;
                    let output = self.runtime.empty_f32([seq_len, hidden_size])?;
                    let profile = self
                        .runtime
                        .profile_full_attention_q4_block_prefill_fused_with_scratch_and_cache(
                            FullAttentionQ4F32PrefillEncodeInputs {
                                input: &hidden,
                                output: &output,
                                weights: weights.block_weights(),
                                cache: cache.runtime_cache(),
                                dispatch,
                                scratch: &scratch,
                            },
                        )?;
                    cache.mark_appended(seq_len);
                    return Ok(QwenMlxFullAttentionPrefillProfile {
                        layer_index,
                        seq_len,
                        steps: profile.steps,
                    });
                }
            }
        }

        Err(RuntimeError::new(
            "QwenMlxMetalSession profile requires at least one full_attention layer",
        )
        .into())
    }

    /// Run token-id prefill and prepare the session for subsequent decode calls.
    pub fn prefill_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill_logits_batched(token_ids)
    }

    /// Run batched token-id prefill and hydrate the session cache stack.
    pub fn prefill_logits_batched(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.prefill_hidden_batched_tensor(token_ids)?;
        let logits = qwen_mlx_tied_logits_metal_fused_tensor_with_weight(
            self.runtime,
            &hidden,
            self.model,
            &self.weights.embed_tokens,
        )?;
        let output = logits.read_f32()?;
        self.decoded_len = token_ids.len();
        Ok(output)
    }

    /// Run batched prefill and project only the final token to tied logits.
    pub fn prefill_last_logits_batched(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.prefill_hidden_batched_tensor(token_ids)?;
        let last_hidden = last_hidden_row_tensor(
            self.runtime,
            &hidden,
            token_ids.len(),
            self.model.config.text_config.hidden_size,
        )?;
        let logits = qwen_mlx_tied_logits_metal_fused_tensor_with_weight(
            self.runtime,
            &last_hidden,
            self.model,
            &self.weights.embed_tokens,
        )?;
        let output = logits.read_f32()?;
        self.decoded_len = token_ids.len();
        Ok(output)
    }

    /// Run batched token-id prefill to final normalized hidden states.
    pub fn prefill_hidden_batched(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.prefill_hidden_batched_tensor(token_ids)?;
        let output = hidden.read_f32()?;
        self.decoded_len = token_ids.len();
        Ok(output)
    }

    /// Run prefill followed by one or more decode tokens and read back only the final hidden state.
    pub fn prefill_decode_hidden_batched(
        &mut self,
        prefix_token_ids: &[u32],
        decode_token_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let hidden = self.prefill_decode_hidden_tensor(prefix_token_ids, decode_token_ids)?;
        hidden.read_f32()
    }

    /// Run prefill followed by one or more decode tokens and read back only the final logits.
    pub fn prefill_decode_logits_batched(
        &mut self,
        prefix_token_ids: &[u32],
        decode_token_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let hidden = self.prefill_decode_hidden_tensor(prefix_token_ids, decode_token_ids)?;
        let logits = qwen_mlx_tied_logits_metal_fused_tensor_with_weight(
            self.runtime,
            &hidden,
            self.model,
            &self.weights.embed_tokens,
        )?;
        logits.read_f32()
    }

    fn prefill_hidden_batched_tensor(&mut self, token_ids: &[u32]) -> Result<Tensor<'rt>> {
        validate_token_ids(token_ids, self.model, "QwenMlxMetalSession::prefill_logits")?;
        if token_ids.len() > self.max_seq_len {
            return Err(RuntimeError::new(format!(
                "QwenMlxMetalSession::prefill_logits token count {} exceeds max_seq_len {}",
                token_ids.len(),
                self.max_seq_len
            ))
            .into());
        }

        self.reset_decode_cache()?;
        validate_session_layer_stack(
            self.model.layers.len(),
            self.weights.layers.len(),
            self.layer_caches.len(),
            "QwenMlxMetalSession::prefill_logits",
        )?;
        if self.full_attention_prefill_scratch.len() != self.model.layers.len() {
            return Err(RuntimeError::new(format!(
                "QwenMlxMetalSession::prefill_logits scratch layer count {} does not match model layer count {}",
                self.full_attention_prefill_scratch.len(),
                self.model.layers.len()
            ))
            .into());
        }
        if qwen_mlx_session_single_batch_prefill_supported(&self.weights) {
            return self.prefill_hidden_batched_tensor_single_batch(token_ids);
        }
        let mut hidden = qwen_mlx_embed_tokens_metal_fused_tensor_with_weight(
            self.runtime,
            token_ids,
            self.model,
            &self.weights.embed_tokens,
        )?;
        let full_config =
            QwenFullAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let linear_config =
            QwenLinearAttentionConfig::from_text_config(&self.model.config.text_config)?;
        for (((model_layer, weights), cache), full_attention_scratch) in self
            .model
            .layers
            .iter()
            .zip(self.weights.layers.iter())
            .zip(self.layer_caches.iter_mut())
            .zip(self.full_attention_prefill_scratch.iter_mut())
        {
            hidden = qwen_mlx_session_prefill_layer(
                self.runtime,
                hidden,
                model_layer,
                weights,
                QwenMlxMetalPrefillLayerState {
                    cache,
                    full_attention_scratch,
                },
                &full_config,
                &linear_config,
            )?;
        }
        let hidden = self.runtime.rms_norm_f32(
            &hidden,
            &self.weights.norm_weight,
            self.model.config.text_config.rms_norm_eps,
        )?;
        Ok(hidden)
    }

    fn prefill_hidden_batched_tensor_single_batch(
        &mut self,
        token_ids: &[u32],
    ) -> Result<Tensor<'rt>> {
        if qwen_mlx_session_low_memory_prefill_enabled(token_ids.len()) {
            return self.prefill_hidden_batched_tensor_single_batch_low_memory(token_ids);
        }

        self.ensure_prefill_scratch(token_ids.len())?;
        let hidden_size = self.model.config.text_config.hidden_size;
        let final_hidden = self.runtime.empty_f32([token_ids.len(), hidden_size])?;
        let token_buffer = self.runtime.buffer_from_u32_slice(token_ids)?;
        let full_config =
            QwenFullAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let linear_config =
            QwenLinearAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let full_dispatch = full_attention_q4_dispatch(&full_config);
        let linear_dispatch = linear_attention_q4_dispatch(&linear_config);
        let prefill_scratch = self
            .prefill_scratch
            .as_ref()
            .ok_or_else(|| RuntimeError::new("QwenMlxMetalSession prefill scratch is missing"))?;
        let mut commands = self.runtime.begin_commands()?;
        self.runtime.encode_embedding_q4_f32_tensor(
            &mut commands,
            EmbeddingQ4F32EncodeInputs {
                token_ids: &token_buffer,
                weight: &self.weights.embed_tokens,
                output: &prefill_scratch.hidden_a,
                dispatch: EmbeddingQ4F32Dispatch {
                    token_count: token_ids.len(),
                    vocab_size: self.weights.embed_tokens.out_features(),
                    hidden_size: self.weights.embed_tokens.in_features(),
                    group_size: self.weights.embed_tokens.group_size(),
                    groups_per_row: self.weights.embed_tokens.groups_per_row(),
                },
            },
        )?;
        let mut input = &prefill_scratch.hidden_a;

        for (((model_layer, weights), cache), layer_index) in self
            .model
            .layers
            .iter()
            .zip(self.weights.layers.iter())
            .zip(self.layer_caches.iter())
            .zip(0..)
        {
            let output = if layer_index % 2 == 0 {
                &prefill_scratch.hidden_b
            } else {
                &prefill_scratch.hidden_a
            };
            match (model_layer, weights, cache) {
                (
                    QwenMlxLayerWeights::FullAttention(_),
                    QwenMlxMetalSessionLayerWeights::FullAttention(weights),
                    QwenMlxMetalSessionLayerCache::FullAttention(cache),
                ) => {
                    let scratch = prefill_scratch.full_attention.as_ref().ok_or_else(|| {
                        RuntimeError::new("QwenMlxMetalSession full prefill scratch is missing")
                    })?;
                    self.runtime
                        .encode_full_attention_q4_block_prefill_fused_with_scratch_and_cache(
                            &mut commands,
                            FullAttentionQ4F32PrefillEncodeInputs {
                                input,
                                output,
                                weights: weights.block_weights(),
                                cache: cache.runtime_cache(),
                                dispatch: full_dispatch,
                                scratch,
                            },
                        )?;
                }
                (
                    QwenMlxLayerWeights::LinearAttention(_),
                    QwenMlxMetalSessionLayerWeights::LinearAttention(weights),
                    QwenMlxMetalSessionLayerCache::LinearAttention(cache),
                ) => {
                    let scratch = prefill_scratch.linear_attention.as_ref().ok_or_else(|| {
                        RuntimeError::new("QwenMlxMetalSession linear prefill scratch is missing")
                    })?;
                    self.runtime
                        .encode_linear_attention_q4_block_prefill_fused_with_scratch_and_state(
                            &mut commands,
                            LinearAttentionQ4F32PrefillEncodeInputs {
                                input,
                                output,
                                weights: weights.block_weights(),
                                recurrent_state: cache.recurrent_state(),
                                conv_history: cache.conv_history(),
                                dispatch: linear_dispatch,
                                scratch,
                            },
                        )?;
                }
                _ => {
                    return Err(RuntimeError::new("QwenMlxMetalSession layer type mismatch").into())
                }
            }
            input = output;
        }

        self.runtime.encode_rms_norm_f32_tensor(
            &mut commands,
            input,
            &self.weights.norm_weight,
            &final_hidden,
            self.model.config.text_config.rms_norm_eps,
        )?;
        commands.commit_and_wait()?;
        for cache in &mut self.layer_caches {
            match cache {
                QwenMlxMetalSessionLayerCache::FullAttention(cache) => {
                    cache.mark_appended(token_ids.len());
                }
                QwenMlxMetalSessionLayerCache::LinearAttention(cache) => {
                    cache.mark_prefilled(token_ids.len());
                }
            }
        }
        Ok(final_hidden)
    }

    fn prefill_hidden_batched_tensor_single_batch_low_memory(
        &mut self,
        token_ids: &[u32],
    ) -> Result<Tensor<'rt>> {
        self.release_prefill_scratch();

        let seq_len = token_ids.len();
        let hidden_size = self.model.config.text_config.hidden_size;
        let hidden_a = self.runtime.empty_f32([seq_len, hidden_size])?;
        let hidden_b = self.runtime.empty_f32([seq_len, hidden_size])?;
        let final_hidden = self.runtime.empty_f32([seq_len, hidden_size])?;
        let token_buffer = self.runtime.buffer_from_u32_slice(token_ids)?;
        let full_config =
            QwenFullAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let linear_config =
            QwenLinearAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let full_dispatch = full_attention_q4_dispatch(&full_config);
        let linear_dispatch = linear_attention_q4_dispatch(&linear_config);
        let temporary_affine_policy =
            QwenMlxMetalSessionWeightUploadPolicy::temporary_prefill_fast();
        let temporary_full_attention_policy =
            QwenMlxMetalSessionWeightUploadPolicy::temporary_full_attention_prefill_fast();

        let mut input = &hidden_a;
        let mut layer_index = 0;
        let mut full_attention_scratch: Option<FullAttentionQ4F32Scratch<'rt>> = None;
        let mut linear_attention_scratch: Option<LinearAttentionQ4F32PrefillScratch<'rt>> = None;
        while layer_index < self.model.layers.len() {
            let group_start = layer_index;
            let mut group_end = group_start;
            while group_end < self.model.layers.len()
                && group_end - group_start < LOW_MEMORY_PREFILL_GROUP_MAX_LAYERS
            {
                let is_full_attention = matches!(
                    self.model.layers[group_end],
                    QwenMlxLayerWeights::FullAttention(_)
                );
                group_end += 1;
                if is_full_attention {
                    break;
                }
            }

            let mut group_weights = Vec::with_capacity(group_end - group_start);
            for model_layer in &self.model.layers[group_start..group_end] {
                group_weights.push(match model_layer {
                    QwenMlxLayerWeights::FullAttention(layer) => {
                        QwenMlxMetalSessionLayerWeights::FullAttention(Box::new(
                            QwenMlxMetalFullAttentionLayerWeights::upload(
                                self.runtime,
                                layer,
                                &full_config,
                                temporary_full_attention_policy,
                            )?,
                        ))
                    }
                    QwenMlxLayerWeights::LinearAttention(layer) => {
                        QwenMlxMetalSessionLayerWeights::LinearAttention(Box::new(
                            QwenMlxMetalLinearAttentionLayerWeights::upload(
                                self.runtime,
                                layer,
                                &linear_config,
                                temporary_affine_policy,
                            )?,
                        ))
                    }
                });
            }

            let mut commands = self.runtime.begin_commands()?;
            if group_start == 0 {
                self.runtime.encode_embedding_q4_f32_tensor(
                    &mut commands,
                    EmbeddingQ4F32EncodeInputs {
                        token_ids: &token_buffer,
                        weight: &self.weights.embed_tokens,
                        output: &hidden_a,
                        dispatch: EmbeddingQ4F32Dispatch {
                            token_count: seq_len,
                            vocab_size: self.weights.embed_tokens.out_features(),
                            hidden_size: self.weights.embed_tokens.in_features(),
                            group_size: self.weights.embed_tokens.group_size(),
                            groups_per_row: self.weights.embed_tokens.groups_per_row(),
                        },
                    },
                )?;
            }

            let mut group_layers = 0;
            while layer_index < self.model.layers.len()
                && layer_index < group_end
                && group_layers < LOW_MEMORY_PREFILL_GROUP_MAX_LAYERS
            {
                let output = if layer_index % 2 == 0 {
                    &hidden_b
                } else {
                    &hidden_a
                };
                let model_layer = &self.model.layers[layer_index];
                let weights = &group_weights[layer_index - group_start];
                let cache = &self.layer_caches[layer_index];
                let encoded_full_attention = match (model_layer, weights, cache) {
                    (
                        QwenMlxLayerWeights::FullAttention(_),
                        QwenMlxMetalSessionLayerWeights::FullAttention(weights),
                        QwenMlxMetalSessionLayerCache::FullAttention(cache),
                    ) => {
                        if full_attention_scratch.is_none() {
                            full_attention_scratch = Some(self.runtime.full_attention_q4_scratch(
                                input,
                                weights.block_weights(),
                                full_dispatch,
                            )?);
                        }
                        let scratch = full_attention_scratch.as_ref().ok_or_else(|| {
                            RuntimeError::new("QwenMlxMetalSession full prefill scratch is missing")
                        })?;
                        self.runtime
                            .encode_full_attention_q4_block_prefill_fused_with_scratch_and_cache(
                                &mut commands,
                                FullAttentionQ4F32PrefillEncodeInputs {
                                    input,
                                    output,
                                    weights: weights.block_weights(),
                                    cache: cache.runtime_cache(),
                                    dispatch: full_dispatch,
                                    scratch,
                                },
                            )?;
                        true
                    }
                    (
                        QwenMlxLayerWeights::LinearAttention(_),
                        QwenMlxMetalSessionLayerWeights::LinearAttention(weights),
                        QwenMlxMetalSessionLayerCache::LinearAttention(cache),
                    ) => {
                        if linear_attention_scratch.is_none() {
                            linear_attention_scratch =
                                Some(self.runtime.linear_attention_q4_prefill_scratch(
                                    input,
                                    weights.block_weights(),
                                    cache.recurrent_state(),
                                    cache.conv_history(),
                                    linear_dispatch,
                                )?);
                        }
                        let scratch = linear_attention_scratch.as_ref().ok_or_else(|| {
                            RuntimeError::new(
                                "QwenMlxMetalSession linear prefill scratch is missing",
                            )
                        })?;
                        self.runtime
                            .encode_linear_attention_q4_block_prefill_fused_with_scratch_and_state(
                                &mut commands,
                                LinearAttentionQ4F32PrefillEncodeInputs {
                                    input,
                                    output,
                                    weights: weights.block_weights(),
                                    recurrent_state: cache.recurrent_state(),
                                    conv_history: cache.conv_history(),
                                    dispatch: linear_dispatch,
                                    scratch,
                                },
                            )?;
                        false
                    }
                    _ => {
                        return Err(
                            RuntimeError::new("QwenMlxMetalSession layer type mismatch").into()
                        )
                    }
                };
                input = output;
                layer_index += 1;
                group_layers += 1;
                if encoded_full_attention {
                    break;
                }
            }

            if layer_index == self.model.layers.len() {
                self.runtime.encode_rms_norm_f32_tensor(
                    &mut commands,
                    input,
                    &self.weights.norm_weight,
                    &final_hidden,
                    self.model.config.text_config.rms_norm_eps,
                )?;
            }
            commands.commit_and_wait()?;
        }

        for cache in &mut self.layer_caches {
            match cache {
                QwenMlxMetalSessionLayerCache::FullAttention(cache) => {
                    cache.mark_appended(seq_len);
                }
                QwenMlxMetalSessionLayerCache::LinearAttention(cache) => {
                    cache.mark_prefilled(seq_len);
                }
            }
        }
        Ok(final_hidden)
    }

    fn ensure_prefill_scratch(&mut self, seq_len: usize) -> Result<()> {
        if self
            .prefill_scratch
            .as_ref()
            .is_some_and(|scratch| scratch.seq_len == seq_len)
        {
            return Ok(());
        }
        self.prefill_scratch = Some(create_session_prefill_scratch(
            self.runtime,
            self.model,
            &self.weights,
            &self.layer_caches,
            seq_len,
        )?);
        Ok(())
    }

    fn prefill_decode_hidden_tensor(
        &mut self,
        prefix_token_ids: &[u32],
        decode_token_ids: &[u32],
    ) -> Result<Tensor<'rt>> {
        if prefix_token_ids
            .len()
            .checked_add(decode_token_ids.len())
            .is_none_or(|token_count| token_count > self.max_seq_len)
        {
            return Err(RuntimeError::new(format!(
                "QwenMlxMetalSession::prefill_decode token count {} + {} exceeds max_seq_len {}",
                prefix_token_ids.len(),
                decode_token_ids.len(),
                self.max_seq_len
            ))
            .into());
        }
        let mut hidden = self.prefill_hidden_batched_tensor(prefix_token_ids)?;
        self.decoded_len = prefix_token_ids.len();
        for token_id in decode_token_ids {
            hidden = self.decode_hidden_tensor(*token_id)?;
            self.decoded_len += 1;
        }
        Ok(hidden)
    }

    /// Decode one token using the cache state stored in this session.
    pub fn decode_logits(&mut self, token_id: u32) -> Result<Vec<f32>> {
        let hidden = self.decode_hidden_tensor(token_id)?;
        let logits = qwen_mlx_tied_logits_metal_fused_tensor_with_weight(
            self.runtime,
            &hidden,
            self.model,
            &self.weights.embed_tokens,
        )?;
        let output = logits.read_f32()?;
        self.decoded_len += 1;
        Ok(output)
    }

    /// Decode one token to final normalized hidden state.
    pub fn decode_hidden(&mut self, token_id: u32) -> Result<Vec<f32>> {
        let hidden = self.decode_hidden_tensor(token_id)?;
        let output = hidden.read_f32()?;
        self.decoded_len += 1;
        Ok(output)
    }

    fn decode_hidden_tensor(&mut self, token_id: u32) -> Result<Tensor<'rt>> {
        validate_token_ids(
            std::slice::from_ref(&token_id),
            self.model,
            "QwenMlxMetalSession::decode_logits",
        )?;
        if self.decoded_len >= self.max_seq_len {
            return Err(RuntimeError::new(format!(
                "QwenMlxMetalSession::decode_logits would exceed max_seq_len {}",
                self.max_seq_len
            ))
            .into());
        }
        validate_session_layer_stack(
            self.model.layers.len(),
            self.weights.layers.len(),
            self.layer_caches.len(),
            "QwenMlxMetalSession::decode_logits",
        )?;
        if self.decode_scratch.is_some() {
            return self.decode_hidden_tensor_single_batch(token_id);
        }
        let mut hidden = qwen_mlx_embed_tokens_metal_fused_tensor_with_weight(
            self.runtime,
            &[token_id],
            self.model,
            &self.weights.embed_tokens,
        )?;
        let full_config =
            QwenFullAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let linear_config =
            QwenLinearAttentionConfig::from_text_config(&self.model.config.text_config)?;
        for ((model_layer, weights), cache) in self
            .model
            .layers
            .iter()
            .zip(self.weights.layers.iter())
            .zip(self.layer_caches.iter_mut())
        {
            hidden = qwen_mlx_session_decode_layer(
                self.runtime,
                hidden,
                model_layer,
                weights,
                cache,
                &full_config,
                &linear_config,
            )?;
        }
        let hidden = self.runtime.rms_norm_f32(
            &hidden,
            &self.weights.norm_weight,
            self.model.config.text_config.rms_norm_eps,
        )?;
        Ok(hidden)
    }

    fn decode_hidden_tensor_single_batch(&mut self, token_id: u32) -> Result<Tensor<'rt>> {
        let embedding = qwen_mlx_embed_tokens_metal_fused_tensor_with_weight(
            self.runtime,
            &[token_id],
            self.model,
            &self.weights.embed_tokens,
        )?;
        let hidden_size = self.model.config.text_config.hidden_size;
        let final_hidden = self.runtime.empty_f32([1, hidden_size])?;
        let full_config =
            QwenFullAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let linear_config =
            QwenLinearAttentionConfig::from_text_config(&self.model.config.text_config)?;
        let full_dispatch = full_attention_q4_dispatch(&full_config);
        let linear_dispatch = linear_attention_q4_dispatch(&linear_config);
        let decode_scratch = self
            .decode_scratch
            .as_ref()
            .ok_or_else(|| RuntimeError::new("QwenMlxMetalSession decode scratch is missing"))?;
        let mut commands = self.runtime.begin_commands()?;
        let mut input = &embedding;

        for (((model_layer, weights), cache), layer_index) in self
            .model
            .layers
            .iter()
            .zip(self.weights.layers.iter())
            .zip(self.layer_caches.iter())
            .zip(0..)
        {
            let output = if layer_index % 2 == 0 {
                &decode_scratch.hidden_a
            } else {
                &decode_scratch.hidden_b
            };
            match (model_layer, weights, cache) {
                (
                    QwenMlxLayerWeights::FullAttention(_),
                    QwenMlxMetalSessionLayerWeights::FullAttention(weights),
                    QwenMlxMetalSessionLayerCache::FullAttention(cache),
                ) => {
                    let scratch = decode_scratch.full_attention.as_ref().ok_or_else(|| {
                        RuntimeError::new("QwenMlxMetalSession full decode scratch is missing")
                    })?;
                    self.runtime
                        .encode_full_attention_q4_block_decode_fused_with_scratch_and_cache(
                            &mut commands,
                            FullAttentionQ4F32DecodeEncodeInputs {
                                input,
                                output,
                                weights: weights.block_weights(),
                                cache: cache.runtime_cache(),
                                dispatch: full_dispatch,
                                scratch,
                            },
                        )?;
                }
                (
                    QwenMlxLayerWeights::LinearAttention(_),
                    QwenMlxMetalSessionLayerWeights::LinearAttention(weights),
                    QwenMlxMetalSessionLayerCache::LinearAttention(cache),
                ) => {
                    let scratch = decode_scratch.linear_attention.as_ref().ok_or_else(|| {
                        RuntimeError::new("QwenMlxMetalSession linear decode scratch is missing")
                    })?;
                    self.runtime
                        .encode_linear_attention_q4_block_decode_fused_with_scratch_and_state(
                            &mut commands,
                            LinearAttentionQ4F32DecodeEncodeInputs {
                                input,
                                output,
                                weights: weights.block_weights(),
                                recurrent_state: cache.recurrent_state(),
                                conv_history: cache.conv_history(),
                                history_len: cache.history_len(),
                                dispatch: linear_dispatch,
                                scratch,
                            },
                        )?;
                }
                _ => {
                    return Err(RuntimeError::new("QwenMlxMetalSession layer type mismatch").into())
                }
            }
            input = output;
        }

        self.runtime.encode_rms_norm_f32_tensor(
            &mut commands,
            input,
            &self.weights.norm_weight,
            &final_hidden,
            self.model.config.text_config.rms_norm_eps,
        )?;
        commands.commit_and_wait()?;
        for cache in &mut self.layer_caches {
            match cache {
                QwenMlxMetalSessionLayerCache::FullAttention(cache) => cache.mark_appended(1),
                QwenMlxMetalSessionLayerCache::LinearAttention(cache) => cache.mark_decoded(),
            }
        }
        Ok(final_hidden)
    }
}

fn create_session_layer_caches<'rt>(
    runtime: &'rt MetalRuntime,
    model: &QwenMlxModelWeights,
    max_seq_len: usize,
) -> Result<Vec<QwenMlxMetalSessionLayerCache<'rt>>> {
    let full_config = QwenFullAttentionConfig::from_text_config(&model.config.text_config)?;
    let linear_config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
    let mut caches = Vec::with_capacity(model.layers.len());
    for layer in &model.layers {
        caches.push(match layer {
            QwenMlxLayerWeights::FullAttention(_) => {
                QwenMlxMetalSessionLayerCache::FullAttention(QwenFullAttentionMetalKvCache::new(
                    runtime,
                    full_config.num_key_value_heads,
                    full_config.head_dim,
                    max_seq_len,
                )?)
            }
            QwenMlxLayerWeights::LinearAttention(_) => {
                QwenMlxMetalSessionLayerCache::LinearAttention(QwenLinearAttentionMetalCache::new(
                    runtime,
                    linear_config.num_key_heads,
                    linear_config.num_value_heads,
                    linear_config.key_head_dim,
                    linear_config.value_head_dim,
                    linear_config.qkv_features,
                    linear_config.conv_kernel_dim,
                )?)
            }
        });
    }
    Ok(caches)
}

fn create_session_decode_scratch<'rt>(
    runtime: &'rt MetalRuntime,
    model: &QwenMlxModelWeights,
    weights: &QwenMlxMetalSessionWeights<'rt>,
) -> Result<Option<QwenMlxMetalDecodeScratch<'rt>>> {
    if !qwen_mlx_session_single_batch_decode_supported(weights) {
        return Ok(None);
    }

    let full_config = QwenFullAttentionConfig::from_text_config(&model.config.text_config)?;
    let linear_config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
    let hidden_size = model.config.text_config.hidden_size;
    let hidden_a = runtime.empty_f32([1, hidden_size])?;
    let hidden_b = runtime.empty_f32([1, hidden_size])?;
    let decode_input = runtime.empty_f32([1, hidden_size])?;

    let mut full_attention = None;
    let mut linear_attention = None;
    for weights in &weights.layers {
        match weights {
            QwenMlxMetalSessionLayerWeights::FullAttention(weights) => {
                if full_attention.is_none() {
                    full_attention = Some(runtime.full_attention_q4_decode_scratch(
                        &decode_input,
                        weights.block_weights(),
                        full_attention_q4_dispatch(&full_config),
                    )?);
                }
            }
            QwenMlxMetalSessionLayerWeights::LinearAttention(weights) => {
                if linear_attention.is_none() {
                    linear_attention = Some(runtime.linear_attention_q4_decode_scratch(
                        weights.block_weights(),
                        linear_attention_q4_dispatch(&linear_config),
                    )?);
                }
            }
        }
    }

    Ok(Some(QwenMlxMetalDecodeScratch {
        hidden_a,
        hidden_b,
        full_attention,
        linear_attention,
    }))
}

fn create_session_prefill_scratch<'rt>(
    runtime: &'rt MetalRuntime,
    model: &QwenMlxModelWeights,
    weights: &QwenMlxMetalSessionWeights<'rt>,
    layer_caches: &[QwenMlxMetalSessionLayerCache<'rt>],
    seq_len: usize,
) -> Result<QwenMlxMetalPrefillScratch<'rt>> {
    if seq_len == 0 {
        return Err(RuntimeError::new("QwenMlxMetalSession prefill seq_len must be > 0").into());
    }
    if !qwen_mlx_session_single_batch_prefill_supported(weights) {
        return Err(
            RuntimeError::new("QwenMlxMetalSession single-batch prefill is not supported").into(),
        );
    }
    validate_session_layer_stack(
        model.layers.len(),
        weights.layers.len(),
        layer_caches.len(),
        "QwenMlxMetalSession::prefill_scratch",
    )?;

    let full_config = QwenFullAttentionConfig::from_text_config(&model.config.text_config)?;
    let linear_config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
    let hidden_size = model.config.text_config.hidden_size;
    let hidden_a = runtime.empty_f32([seq_len, hidden_size])?;
    let hidden_b = runtime.empty_f32([seq_len, hidden_size])?;

    let mut full_attention = None;
    let mut linear_attention = None;
    for (weights, cache) in weights.layers.iter().zip(layer_caches.iter()) {
        match (weights, cache) {
            (
                QwenMlxMetalSessionLayerWeights::FullAttention(weights),
                QwenMlxMetalSessionLayerCache::FullAttention(_),
            ) => {
                if full_attention.is_none() {
                    full_attention = Some(runtime.full_attention_q4_scratch(
                        &hidden_a,
                        weights.block_weights(),
                        full_attention_q4_dispatch(&full_config),
                    )?);
                }
            }
            (
                QwenMlxMetalSessionLayerWeights::LinearAttention(weights),
                QwenMlxMetalSessionLayerCache::LinearAttention(cache),
            ) => {
                if linear_attention.is_none() {
                    linear_attention = Some(runtime.linear_attention_q4_prefill_scratch(
                        &hidden_a,
                        weights.block_weights(),
                        cache.recurrent_state(),
                        cache.conv_history(),
                        linear_attention_q4_dispatch(&linear_config),
                    )?);
                }
            }
            _ => return Err(RuntimeError::new("QwenMlxMetalSession layer type mismatch").into()),
        }
    }

    Ok(QwenMlxMetalPrefillScratch {
        seq_len,
        hidden_a,
        hidden_b,
        full_attention,
        linear_attention,
    })
}

fn validate_session_layer_stack(
    model_layers: usize,
    weight_layers: usize,
    cache_layers: usize,
    op: &str,
) -> Result<()> {
    if model_layers != weight_layers || model_layers != cache_layers {
        return Err(RuntimeError::new(format!(
            "{op} layer stack mismatch: model={model_layers}, weights={weight_layers}, caches={cache_layers}"
        ))
        .into());
    }
    Ok(())
}

fn qwen_mlx_session_prefill_layer<'rt>(
    runtime: &'rt MetalRuntime,
    input: Tensor<'rt>,
    model_layer: &QwenMlxLayerWeights,
    weights: &QwenMlxMetalSessionLayerWeights<'rt>,
    state: QwenMlxMetalPrefillLayerState<'_, 'rt>,
    full_config: &QwenFullAttentionConfig,
    linear_config: &QwenLinearAttentionConfig,
) -> Result<Tensor<'rt>> {
    let QwenMlxMetalPrefillLayerState {
        cache,
        full_attention_scratch,
    } = state;
    match (model_layer, weights, cache) {
        (
            QwenMlxLayerWeights::FullAttention(_),
            QwenMlxMetalSessionLayerWeights::FullAttention(weights),
            QwenMlxMetalSessionLayerCache::FullAttention(cache),
        ) => qwen_mlx_session_full_attention_block_prefill(
            runtime,
            input,
            weights,
            cache,
            full_attention_scratch,
            full_config,
        ),
        (
            QwenMlxLayerWeights::LinearAttention(_),
            QwenMlxMetalSessionLayerWeights::LinearAttention(weights),
            QwenMlxMetalSessionLayerCache::LinearAttention(cache),
        ) => qwen_mlx_session_linear_attention_block_prefill(
            runtime,
            input,
            weights,
            cache,
            linear_config,
        ),
        _ => Err(RuntimeError::new("QwenMlxMetalSession layer type mismatch").into()),
    }
}

fn qwen_mlx_session_decode_layer<'rt>(
    runtime: &'rt MetalRuntime,
    input: Tensor<'rt>,
    model_layer: &QwenMlxLayerWeights,
    weights: &QwenMlxMetalSessionLayerWeights<'rt>,
    cache: &mut QwenMlxMetalSessionLayerCache<'rt>,
    full_config: &QwenFullAttentionConfig,
    linear_config: &QwenLinearAttentionConfig,
) -> Result<Tensor<'rt>> {
    match (model_layer, weights, cache) {
        (
            QwenMlxLayerWeights::FullAttention(_),
            QwenMlxMetalSessionLayerWeights::FullAttention(weights),
            QwenMlxMetalSessionLayerCache::FullAttention(cache),
        ) => qwen_mlx_session_full_attention_block_decode(
            runtime,
            input,
            weights,
            cache,
            full_config,
        ),
        (
            QwenMlxLayerWeights::LinearAttention(_),
            QwenMlxMetalSessionLayerWeights::LinearAttention(weights),
            QwenMlxMetalSessionLayerCache::LinearAttention(cache),
        ) => qwen_mlx_session_linear_attention_block_decode(
            runtime,
            input,
            weights,
            cache,
            linear_config,
        ),
        _ => Err(RuntimeError::new("QwenMlxMetalSession layer type mismatch").into()),
    }
}

fn qwen_mlx_session_full_attention_block_prefill<'rt>(
    runtime: &'rt MetalRuntime,
    input: Tensor<'rt>,
    weights: &QwenMlxMetalFullAttentionLayerWeights<'rt>,
    cache: &mut QwenFullAttentionMetalKvCache<'rt>,
    full_attention_scratch: &mut Option<FullAttentionQ4F32Scratch<'rt>>,
    config: &QwenFullAttentionConfig,
) -> Result<Tensor<'rt>> {
    let seq_len = validate_prefill_hidden_tensor(
        &input,
        config.hidden_size,
        "QwenMlxMetalSession full_attention prefill",
    )?;
    if full_attention_scratch_prefill_supported(weights) {
        return qwen_mlx_session_full_attention_block_prefill_scratch(
            runtime,
            input,
            weights,
            cache,
            full_attention_scratch,
            config,
            seq_len,
        );
    }
    let attention_input = runtime.rms_norm_f32(
        &input,
        &weights.input_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let projections =
        qwen_mlx_session_full_attention_input_projections(runtime, &attention_input, weights)?;
    let (q, q_gate) = runtime.split_q_gate_f32(
        &projections.q_and_gate,
        config.num_attention_heads,
        config.head_dim,
    )?;
    let k = projections
        .k
        .reshape([seq_len * config.num_key_value_heads, config.head_dim])?;
    let v = projections
        .v
        .reshape([seq_len * config.num_key_value_heads, config.head_dim])?;
    let (q, k) = qwen_mlx_session_qk_norms(
        runtime,
        &q,
        &weights.q_norm_weight,
        &k,
        &weights.k_norm_weight,
        config.rms_norm_epsilon,
    )?;
    let q = runtime.rope_f32(
        &q,
        seq_len,
        config.num_attention_heads,
        config.head_dim,
        config.rotary_dim,
        config.rope_theta,
    )?;
    let k = runtime.rope_f32(
        &k,
        seq_len,
        config.num_key_value_heads,
        config.head_dim,
        config.rotary_dim,
        config.rope_theta,
    )?;
    runtime.append_f32_kv_cache(cache.runtime_cache_mut(), &k, &v)?;
    let attention = runtime.causal_attention_f32(
        &q,
        &k,
        &v,
        ironspark_runtime::backend::metal::CausalAttentionF32Dispatch {
            seq_len,
            num_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
        },
    )?;
    let gated = runtime.sigmoid_mul_f32(&q_gate, &attention)?;
    let gated = gated.reshape([seq_len, weights.o_proj.in_features()])?;
    let attention = runtime.linear_q4_fused(&gated, &weights.o_proj, None)?;
    let attention_residual = runtime.add_f32(&input, &attention)?;
    let mlp_input = runtime.rms_norm_f32(
        &attention_residual,
        &weights.post_attention_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let mlp_output = qwen_mlx_session_mlp_metal_fused_tensor(runtime, &mlp_input, &weights.mlp)?;
    runtime.add_f32(&attention_residual, &mlp_output)
}

fn qwen_mlx_session_full_attention_block_prefill_scratch<'rt>(
    runtime: &'rt MetalRuntime,
    input: Tensor<'rt>,
    weights: &QwenMlxMetalFullAttentionLayerWeights<'rt>,
    cache: &mut QwenFullAttentionMetalKvCache<'rt>,
    full_attention_scratch: &mut Option<FullAttentionQ4F32Scratch<'rt>>,
    config: &QwenFullAttentionConfig,
    seq_len: usize,
) -> Result<Tensor<'rt>> {
    let dispatch = full_attention_q4_dispatch(config);
    let needs_scratch = full_attention_scratch
        .as_ref()
        .is_none_or(|scratch| scratch.seq_len() != seq_len);
    if needs_scratch {
        *full_attention_scratch =
            Some(runtime.full_attention_q4_scratch(&input, weights.block_weights(), dispatch)?);
    }
    let scratch = full_attention_scratch
        .as_ref()
        .expect("full attention scratch must be allocated");
    runtime.full_attention_q4_block_prefill_fused_with_scratch_and_cache(
        &input,
        weights.block_weights(),
        cache.runtime_cache_mut(),
        dispatch,
        scratch,
    )
}

fn qwen_mlx_session_full_attention_block_decode<'rt>(
    runtime: &'rt MetalRuntime,
    input: Tensor<'rt>,
    weights: &QwenMlxMetalFullAttentionLayerWeights<'rt>,
    cache: &mut QwenFullAttentionMetalKvCache<'rt>,
    config: &QwenFullAttentionConfig,
) -> Result<Tensor<'rt>> {
    validate_one_token_hidden_tensor(
        &input,
        config.hidden_size,
        "QwenMlxMetalSession full_attention decode",
    )?;
    if full_attention_decode_fused_supported(weights) {
        return runtime.full_attention_q4_block_decode_fused_with_cache(
            &input,
            weights.block_weights(),
            cache.runtime_cache_mut(),
            full_attention_q4_dispatch(config),
        );
    }
    let attention_input = runtime.rms_norm_f32(
        &input,
        &weights.input_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let projections =
        qwen_mlx_session_full_attention_input_projections(runtime, &attention_input, weights)?;
    let (q, q_gate) = runtime.split_q_gate_f32(
        &projections.q_and_gate,
        config.num_attention_heads,
        config.head_dim,
    )?;
    let k = projections
        .k
        .reshape([config.num_key_value_heads, config.head_dim])?;
    let v = projections
        .v
        .reshape([config.num_key_value_heads, config.head_dim])?;
    let (q, k) = qwen_mlx_session_qk_norms(
        runtime,
        &q,
        &weights.q_norm_weight,
        &k,
        &weights.k_norm_weight,
        config.rms_norm_epsilon,
    )?;
    let q = runtime.rope_f32_with_position_offset(
        &q,
        RopeF32Dispatch {
            seq_len: 1,
            num_heads: config.num_attention_heads,
            head_dim: config.head_dim,
            rotary_dim: config.rotary_dim,
            theta: config.rope_theta,
        },
        cache.seq_len(),
    )?;
    let k = runtime.rope_f32_with_position_offset(
        &k,
        RopeF32Dispatch {
            seq_len: 1,
            num_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            rotary_dim: config.rotary_dim,
            theta: config.rope_theta,
        },
        cache.seq_len(),
    )?;
    runtime.append_f32_kv_cache(cache.runtime_cache_mut(), &k, &v)?;
    let attention = runtime.decode_attention_f32_cached(
        &q,
        cache.runtime_cache(),
        config.num_attention_heads,
    )?;
    let gated = runtime.sigmoid_mul_f32(&q_gate, &attention)?;
    let gated = gated.reshape([1, weights.o_proj.in_features()])?;
    let attention = runtime.linear_q4_fused(&gated, &weights.o_proj, None)?;
    let attention_residual = runtime.add_f32(&input, &attention)?;
    let mlp_input = runtime.rms_norm_f32(
        &attention_residual,
        &weights.post_attention_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let mlp_output = qwen_mlx_session_mlp_metal_fused_tensor(runtime, &mlp_input, &weights.mlp)?;
    runtime.add_f32(&attention_residual, &mlp_output)
}

fn qwen_mlx_session_linear_attention_block_prefill<'rt>(
    runtime: &'rt MetalRuntime,
    input: Tensor<'rt>,
    weights: &QwenMlxMetalLinearAttentionLayerWeights<'rt>,
    cache: &mut QwenLinearAttentionMetalCache<'rt>,
    config: &QwenLinearAttentionConfig,
) -> Result<Tensor<'rt>> {
    let seq_len = validate_prefill_hidden_tensor(
        &input,
        config.hidden_size,
        "QwenMlxMetalSession linear_attention prefill",
    )?;
    if linear_attention_qmv_fast_block_supported(weights) {
        return qwen_mlx_session_linear_attention_block_prefill_fused(
            runtime, input, weights, cache, config, seq_len,
        );
    }
    let attention_input = runtime.rms_norm_f32(
        &input,
        &weights.input_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let projections =
        qwen_mlx_session_linear_attention_input_projections(runtime, &attention_input, weights)?;
    let conv_out =
        runtime.depthwise_causal_conv1d_silu_f32(&projections.qkv, &weights.conv1d_weight)?;
    let (q, k, v) = runtime.split_qkv_f32(
        &conv_out,
        config.num_key_heads,
        config.num_value_heads,
        config.key_head_dim,
        config.value_head_dim,
    )?;
    let (q, k) = qwen_mlx_session_qk_norms(
        runtime,
        &q,
        &weights.q_norm_weight,
        &k,
        &weights.k_norm_weight,
        1.0e-6,
    )?;
    let y = runtime.gated_delta_f32_with_state(
        GatedDeltaWithStateF32Inputs {
            q: &q,
            k: &k,
            v: &v,
            a: &projections.a,
            b: &projections.b,
            a_log: &weights.a_log,
            dt_bias: &weights.dt_bias,
            state: cache.recurrent_state(),
        },
        GatedDeltaF32Dispatch {
            seq_len,
            num_key_heads: config.num_key_heads,
            num_value_heads: config.num_value_heads,
            key_head_dim: config.key_head_dim,
            value_head_dim: config.value_head_dim,
        },
    )?;
    hydrate_linear_attention_cache_from_prefill(runtime, cache, &projections.qkv, config, seq_len)?;
    let normed = runtime.rms_norm_f32(
        &y,
        &weights.linear_attn_norm_weight,
        config.rms_norm_epsilon,
    )?;
    let z = projections
        .z
        .reshape([seq_len * config.num_value_heads, config.value_head_dim])?;
    let gated = runtime.silu_mul_f32(&z, &normed)?;
    let gated = gated.reshape([seq_len, config.value_features])?;
    let attention = runtime.linear_q4_fused(&gated, &weights.out_proj, None)?;
    let attention_residual = runtime.add_f32(&input, &attention)?;
    let mlp_input = runtime.rms_norm_f32(
        &attention_residual,
        &weights.post_attention_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let mlp_output = qwen_mlx_session_mlp_metal_fused_tensor(runtime, &mlp_input, &weights.mlp)?;
    runtime.add_f32(&attention_residual, &mlp_output)
}

fn qwen_mlx_session_linear_attention_block_decode<'rt>(
    runtime: &'rt MetalRuntime,
    input: Tensor<'rt>,
    weights: &QwenMlxMetalLinearAttentionLayerWeights<'rt>,
    cache: &mut QwenLinearAttentionMetalCache<'rt>,
    config: &QwenLinearAttentionConfig,
) -> Result<Tensor<'rt>> {
    validate_one_token_hidden_tensor(
        &input,
        config.hidden_size,
        "QwenMlxMetalSession linear_attention decode",
    )?;
    if linear_attention_qmv_fast_block_supported(weights) {
        return qwen_mlx_session_linear_attention_block_decode_fused(
            runtime, input, weights, cache, config,
        );
    }
    let attention_input = runtime.rms_norm_f32(
        &input,
        &weights.input_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let projections =
        qwen_mlx_session_linear_attention_input_projections(runtime, &attention_input, weights)?;
    let conv_out = runtime.linear_attention_decode_conv1d_silu_f32(
        &projections.qkv,
        cache.conv_history(),
        &weights.conv1d_weight,
        cache.history_len(),
    )?;
    let (q, k, v) = runtime.split_qkv_f32(
        &conv_out,
        config.num_key_heads,
        config.num_value_heads,
        config.key_head_dim,
        config.value_head_dim,
    )?;
    let (q, k) = qwen_mlx_session_qk_norms(
        runtime,
        &q,
        &weights.q_norm_weight,
        &k,
        &weights.k_norm_weight,
        1.0e-6,
    )?;
    let y = runtime.gated_delta_step_f32(
        GatedDeltaStepF32Inputs {
            q: &q,
            k: &k,
            v: &v,
            a: &projections.a,
            b: &projections.b,
            a_log: &weights.a_log,
            dt_bias: &weights.dt_bias,
            state: cache.recurrent_state(),
        },
        GatedDeltaStepF32Dispatch {
            num_key_heads: config.num_key_heads,
            num_value_heads: config.num_value_heads,
            key_head_dim: config.key_head_dim,
            value_head_dim: config.value_head_dim,
        },
    )?;
    let normed = runtime.rms_norm_f32(
        &y,
        &weights.linear_attn_norm_weight,
        config.rms_norm_epsilon,
    )?;
    let z = projections
        .z
        .reshape([config.num_value_heads, config.value_head_dim])?;
    let gated = runtime.silu_mul_f32(&z, &normed)?;
    let gated = gated.reshape([1, config.value_features])?;
    let attention = runtime.linear_q4_fused(&gated, &weights.out_proj, None)?;
    cache.mark_decoded();
    let attention_residual = runtime.add_f32(&input, &attention)?;
    let mlp_input = runtime.rms_norm_f32(
        &attention_residual,
        &weights.post_attention_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let mlp_output = qwen_mlx_session_mlp_metal_fused_tensor(runtime, &mlp_input, &weights.mlp)?;
    runtime.add_f32(&attention_residual, &mlp_output)
}

fn qwen_mlx_session_linear_attention_block_prefill_fused<'rt>(
    runtime: &'rt MetalRuntime,
    input: Tensor<'rt>,
    weights: &QwenMlxMetalLinearAttentionLayerWeights<'rt>,
    cache: &mut QwenLinearAttentionMetalCache<'rt>,
    config: &QwenLinearAttentionConfig,
    seq_len: usize,
) -> Result<Tensor<'rt>> {
    let output = runtime.linear_attention_q4_block_prefill_fused_with_state(
        &input,
        weights.block_weights(),
        cache.recurrent_state(),
        cache.conv_history(),
        linear_attention_q4_dispatch(config),
    )?;
    cache.mark_prefilled(seq_len);
    Ok(output)
}

fn qwen_mlx_session_linear_attention_block_decode_fused<'rt>(
    runtime: &'rt MetalRuntime,
    input: Tensor<'rt>,
    weights: &QwenMlxMetalLinearAttentionLayerWeights<'rt>,
    cache: &mut QwenLinearAttentionMetalCache<'rt>,
    config: &QwenLinearAttentionConfig,
) -> Result<Tensor<'rt>> {
    let output = runtime.linear_attention_q4_block_decode_fused_with_state(
        &input,
        weights.block_weights(),
        cache.recurrent_state(),
        cache.conv_history(),
        cache.history_len(),
        linear_attention_q4_dispatch(config),
    )?;
    cache.mark_decoded();
    Ok(output)
}

fn qwen_mlx_session_linear_attention_input_projections<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    weights: &QwenMlxMetalLinearAttentionLayerWeights<'rt>,
) -> Result<QwenMlxLinearAttentionInputProjections<'rt>> {
    let mut outputs = runtime.linear_q4_fused_batch(
        input,
        &[
            &weights.in_proj_qkv,
            &weights.in_proj_z,
            &weights.in_proj_a,
            &weights.in_proj_b,
        ],
    )?;
    let b = pop_linear_attention_projection(&mut outputs, "b")?;
    let a = pop_linear_attention_projection(&mut outputs, "a")?;
    let z = pop_linear_attention_projection(&mut outputs, "z")?;
    let qkv = pop_linear_attention_projection(&mut outputs, "qkv")?;
    Ok(QwenMlxLinearAttentionInputProjections { qkv, z, a, b })
}

fn qwen_mlx_session_full_attention_input_projections<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    weights: &QwenMlxMetalFullAttentionLayerWeights<'rt>,
) -> Result<QwenMlxFullAttentionInputProjections<'rt>> {
    let mut outputs = runtime
        .linear_q4_fused_batch(input, &[&weights.q_proj, &weights.k_proj, &weights.v_proj])?;
    let v = pop_session_tensor(&mut outputs, "v_proj")?;
    let k = pop_session_tensor(&mut outputs, "k_proj")?;
    let q_and_gate = pop_session_tensor(&mut outputs, "q_proj")?;
    Ok(QwenMlxFullAttentionInputProjections { q_and_gate, k, v })
}

fn qwen_mlx_session_qk_norms<'rt>(
    runtime: &'rt MetalRuntime,
    q: &Tensor<'rt>,
    q_weight: &Tensor<'rt>,
    k: &Tensor<'rt>,
    k_weight: &Tensor<'rt>,
    epsilon: f32,
) -> Result<(Tensor<'rt>, Tensor<'rt>)> {
    let mut outputs = runtime.rms_norm_f32_batch(&[
        RmsNormF32Input {
            input: q,
            weight: q_weight,
            epsilon,
        },
        RmsNormF32Input {
            input: k,
            weight: k_weight,
            epsilon,
        },
    ])?;
    let k = pop_session_tensor(&mut outputs, "k_norm")?;
    let q = pop_session_tensor(&mut outputs, "q_norm")?;
    Ok((q, k))
}

fn pop_linear_attention_projection<'rt>(
    outputs: &mut Vec<Tensor<'rt>>,
    name: &str,
) -> Result<Tensor<'rt>> {
    outputs.pop().ok_or_else(|| {
        RuntimeError::new(format!(
            "QwenMlxMetalSession linear_attention projection batch missing {name} output"
        ))
        .into()
    })
}

fn pop_session_tensor<'rt>(outputs: &mut Vec<Tensor<'rt>>, name: &str) -> Result<Tensor<'rt>> {
    outputs.pop().ok_or_else(|| {
        RuntimeError::new(format!(
            "QwenMlxMetalSession batch op missing {name} output"
        ))
        .into()
    })
}

fn hydrate_linear_attention_cache_from_prefill<'rt>(
    runtime: &'rt MetalRuntime,
    cache: &mut QwenLinearAttentionMetalCache<'rt>,
    qkv: &Tensor<'rt>,
    config: &QwenLinearAttentionConfig,
    seq_len: usize,
) -> Result<()> {
    let history_capacity = config.conv_kernel_dim - 1;
    let history_len = seq_len.min(history_capacity);
    if history_len > 0 {
        let source_token_start = seq_len - history_len;
        let source_start = source_token_start * config.qkv_features;
        runtime.copy_f32(
            qkv,
            cache.conv_history(),
            source_start,
            0,
            history_len * config.qkv_features,
        )?;
    }
    cache.mark_prefilled(seq_len);
    Ok(())
}

fn qwen_mlx_session_mlp_metal_fused_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    weights: &QwenMlxMetalMlpWeights<'rt>,
) -> Result<Tensor<'rt>> {
    runtime.mlp_q4_fused(
        input,
        &weights.gate_proj,
        &weights.up_proj,
        &weights.down_proj,
    )
}

fn qwen_mlx_session_single_batch_decode_supported(
    weights: &QwenMlxMetalSessionWeights<'_>,
) -> bool {
    weights.layers.iter().all(|weights| match weights {
        QwenMlxMetalSessionLayerWeights::FullAttention(weights) => {
            full_attention_decode_fused_supported(weights)
        }
        QwenMlxMetalSessionLayerWeights::LinearAttention(weights) => {
            linear_attention_qmv_fast_block_supported(weights)
        }
    })
}

fn qwen_mlx_session_single_batch_prefill_supported(
    weights: &QwenMlxMetalSessionWeights<'_>,
) -> bool {
    qwen_mlx_session_single_batch_decode_supported(weights)
}

fn qwen_mlx_session_low_memory_prefill_enabled(seq_len: usize) -> bool {
    seq_len >= LOW_MEMORY_PREFILL_MIN_TOKENS
}

fn linear_attention_qmv_fast_block_supported(
    weights: &QwenMlxMetalLinearAttentionLayerWeights<'_>,
) -> bool {
    [
        &weights.in_proj_qkv,
        &weights.in_proj_z,
        &weights.in_proj_a,
        &weights.in_proj_b,
        &weights.out_proj,
        &weights.mlp.gate_proj,
        &weights.mlp.up_proj,
        &weights.mlp.down_proj,
    ]
    .into_iter()
    .all(qmv_fast_prefill_weight_supported)
}

fn full_attention_q4_dispatch(config: &QwenFullAttentionConfig) -> FullAttentionQ4F32Dispatch {
    FullAttentionQ4F32Dispatch {
        num_attention_heads: config.num_attention_heads,
        num_key_value_heads: config.num_key_value_heads,
        head_dim: config.head_dim,
        rotary_dim: config.rotary_dim,
        rope_theta: config.rope_theta,
        rms_norm_epsilon: config.rms_norm_epsilon,
    }
}

fn linear_attention_q4_dispatch(
    config: &QwenLinearAttentionConfig,
) -> LinearAttentionQ4F32Dispatch {
    LinearAttentionQ4F32Dispatch {
        hidden_size: config.hidden_size,
        num_key_heads: config.num_key_heads,
        num_value_heads: config.num_value_heads,
        key_head_dim: config.key_head_dim,
        value_head_dim: config.value_head_dim,
        qkv_features: config.qkv_features,
        value_features: config.value_features,
        conv_kernel_dim: config.conv_kernel_dim,
        rms_norm_epsilon: config.rms_norm_epsilon,
    }
}

fn full_attention_scratch_prefill_supported(
    weights: &QwenMlxMetalFullAttentionLayerWeights<'_>,
) -> bool {
    [
        &weights.q_proj,
        &weights.k_proj,
        &weights.v_proj,
        &weights.o_proj,
        &weights.mlp.gate_proj,
        &weights.mlp.up_proj,
        &weights.mlp.down_proj,
    ]
    .into_iter()
    .all(qmv_fast_prefill_weight_supported)
}

fn full_attention_decode_fused_supported(
    weights: &QwenMlxMetalFullAttentionLayerWeights<'_>,
) -> bool {
    [
        &weights.q_proj,
        &weights.k_proj,
        &weights.v_proj,
        &weights.o_proj,
        &weights.mlp.gate_proj,
        &weights.mlp.up_proj,
        &weights.mlp.down_proj,
    ]
    .into_iter()
    .all(qmv_fast_prefill_weight_supported)
}

fn qmv_fast_prefill_weight_supported(weight: &MetalQ4AffineMatrix<'_>) -> bool {
    qmv_fast_prefill_projection_supported(
        weight.group_size(),
        weight.in_features(),
        weight.out_features(),
    )
}

fn qmv_fast_prefill_projection_supported(
    group_size: usize,
    in_features: usize,
    out_features: usize,
) -> bool {
    group_size == 64
        && in_features > 0
        && out_features > 0
        && in_features.is_multiple_of(512)
        && out_features.is_multiple_of(16)
}

fn validate_prefill_hidden_tensor(
    input: &Tensor<'_>,
    hidden_size: usize,
    op: &str,
) -> Result<usize> {
    let dims = input.shape().dims();
    if dims.len() != 2 || dims[0] == 0 || dims[1] != hidden_size {
        return Err(RuntimeError::new(format!(
            "{op} input shape {dims:?} does not match expected [seq_len > 0, {hidden_size}]"
        ))
        .into());
    }
    Ok(dims[0])
}

fn validate_one_token_hidden_tensor(
    input: &Tensor<'_>,
    hidden_size: usize,
    op: &str,
) -> Result<()> {
    let dims = input.shape().dims();
    if dims != [1, hidden_size] {
        return Err(RuntimeError::new(format!(
            "{op} input shape {dims:?} does not match expected [1, {hidden_size}]"
        ))
        .into());
    }
    Ok(())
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

/// Run token-id prefill on Metal and project only the final token to tied logits.
pub fn qwen_mlx_prefill_last_logits_metal_fused(
    runtime: &MetalRuntime,
    token_ids: &[u32],
    model: &QwenMlxModelWeights,
) -> Result<Vec<f32>> {
    validate_token_ids(token_ids, model, "qwen_mlx_prefill_last_logits_metal_fused")?;
    let embeddings = qwen_mlx_embed_tokens_metal_fused_tensor(runtime, token_ids, model)?;
    let hidden = qwen_mlx_model_hidden_metal_fused_tensor(runtime, embeddings, model)?;
    let last_hidden = last_hidden_row_tensor(
        runtime,
        &hidden,
        token_ids.len(),
        model.config.text_config.hidden_size,
    )?;
    let logits = qwen_mlx_tied_logits_metal_fused_tensor(runtime, &last_hidden, model)?;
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
    qwen_mlx_embed_tokens_metal_fused_tensor_with_weight(runtime, token_ids, model, &embed_weight)
}

fn qwen_mlx_embed_tokens_metal_fused_tensor_with_weight<'rt>(
    runtime: &'rt MetalRuntime,
    token_ids: &[u32],
    model: &QwenMlxModelWeights,
    embed_weight: &MetalQ4AffineMatrix<'rt>,
) -> Result<Tensor<'rt>> {
    validate_tied_embedding_shape(
        model,
        "qwen_mlx_embed_tokens_metal_fused_tensor_with_weight",
    )?;
    validate_token_ids(
        token_ids,
        model,
        "qwen_mlx_embed_tokens_metal_fused_tensor_with_weight",
    )?;
    runtime.embedding_q4_fused(token_ids, embed_weight)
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
    qwen_mlx_tied_logits_metal_fused_tensor_with_weight(runtime, hidden, model, &embed_weight)
}

fn qwen_mlx_tied_logits_metal_fused_tensor_with_weight<'rt>(
    runtime: &'rt MetalRuntime,
    hidden: &Tensor<'rt>,
    model: &QwenMlxModelWeights,
    embed_weight: &MetalQ4AffineMatrix<'rt>,
) -> Result<Tensor<'rt>> {
    validate_model_hidden_tensor(
        hidden,
        model,
        "qwen_mlx_tied_logits_metal_fused_tensor_with_weight",
    )?;
    validate_tied_embedding_shape(model, "qwen_mlx_tied_logits_metal_fused_tensor_with_weight")?;
    runtime.linear_q4_fused(hidden, embed_weight, None)
}

fn last_hidden_row_tensor<'rt>(
    runtime: &'rt MetalRuntime,
    hidden: &Tensor<'rt>,
    seq_len: usize,
    hidden_size: usize,
) -> Result<Tensor<'rt>> {
    let dims = hidden.shape().dims();
    if dims != [seq_len, hidden_size] {
        return Err(RuntimeError::new(format!(
            "last_hidden_row_tensor hidden shape {dims:?} does not match expected [{seq_len}, {hidden_size}]"
        ))
        .into());
    }
    let last_hidden = runtime.zeros_f32([1, hidden_size])?;
    runtime.copy_f32(
        hidden,
        &last_hidden,
        (seq_len - 1) * hidden_size,
        0,
        hidden_size,
    )?;
    Ok(last_hidden)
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

#[cfg(test)]
mod tests {
    use super::{
        qmv_fast_prefill_projection_supported, qwen_mlx_session_low_memory_prefill_enabled,
        QwenMlxMetalSessionAllocationReport, LOW_MEMORY_PREFILL_MIN_TOKENS,
    };

    #[test]
    fn qmv_fast_session_weight_support_requires_group64_and_aligned_features() {
        assert!(qmv_fast_prefill_projection_supported(64, 512, 512));
        assert!(qmv_fast_prefill_projection_supported(64, 1024, 16));

        assert!(!qmv_fast_prefill_projection_supported(32, 512, 512));
        assert!(!qmv_fast_prefill_projection_supported(64, 511, 512));
        assert!(!qmv_fast_prefill_projection_supported(64, 512, 15));
    }

    #[test]
    fn session_allocation_report_total_sums_all_categories() {
        let report = QwenMlxMetalSessionAllocationReport {
            model_weights_bytes: 10,
            full_kv_cache_bytes: 20,
            linear_state_cache_bytes: 30,
            prefill_scratch_bytes: 40,
            decode_scratch_bytes: 50,
        };

        assert_eq!(report.total_bytes(), 150);
    }

    #[test]
    fn low_memory_prefill_policy_starts_at_32k_tokens() {
        assert!(!qwen_mlx_session_low_memory_prefill_enabled(
            LOW_MEMORY_PREFILL_MIN_TOKENS - 1
        ));
        assert!(qwen_mlx_session_low_memory_prefill_enabled(
            LOW_MEMORY_PREFILL_MIN_TOKENS
        ));
        assert!(qwen_mlx_session_low_memory_prefill_enabled(
            LOW_MEMORY_PREFILL_MIN_TOKENS + 1
        ));
    }
}
