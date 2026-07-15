//! Safe Metal command batch wrapper.

use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::backend::metal::{
    call_native, sys, MetalBuffer, MetalQ4AffineMatrix, MetalQ4F16ConcatMatrix, MetalRuntime,
};
use crate::error::RuntimeError;
use crate::Result;

/// Command batch for encoding one or more Metal dispatches.
pub struct CommandBatch<'rt> {
    raw: Option<NonNull<sys::IsMetalCommandBatch>>,
    _runtime: PhantomData<&'rt MetalRuntime>,
}

/// Dispatch dimensions for a row-major f32 linear projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearF32Dispatch {
    pub batch_size: usize,
    pub in_features: usize,
    pub out_features: usize,
}

/// Dispatch dimensions for a row-major f32 input by f16 weight projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearF16F32Dispatch {
    pub batch_size: usize,
    pub in_features: usize,
    pub out_features: usize,
}

/// Dispatch dimensions for a row-major f32 input by group-wise q4 weight projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearQ4F32Dispatch {
    pub batch_size: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub group_size: usize,
    pub groups_per_row: usize,
}

/// Dispatch dimensions for q4 embedding row gather.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EmbeddingQ4F32Dispatch {
    pub token_count: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub group_size: usize,
    pub groups_per_row: usize,
}

/// Dispatch dimensions for a depthwise causal conv1d with SiLU activation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DepthwiseConv1dF32Dispatch {
    pub seq_len: usize,
    pub channels: usize,
    pub kernel_dim: usize,
}

/// Dispatch dimensions for single-token linear-attention conv history update.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearAttentionDecodeConv1dF32Dispatch {
    pub channels: usize,
    pub kernel_dim: usize,
    pub history_len: usize,
}

/// Dispatch dimensions for Qwen linear-attention q/k/v split.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitQkvF32Dispatch {
    pub seq_len: usize,
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
}

/// Dispatch dimensions for q/gate split from interleaved per-head blocks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitQGateF32Dispatch {
    pub batch_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
}

/// Dispatch dimensions for splitting concatenated Qwen full-attention q/k/v projections.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitFullAttentionQkvF32Dispatch {
    pub seq_len: usize,
    pub q_features: usize,
    pub k_features: usize,
    pub v_features: usize,
}

/// Dispatch dimensions for splitting concatenated Qwen linear-attention projections.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitLinearAttentionProjectionsF32Dispatch {
    pub seq_len: usize,
    pub qkv_features: usize,
    pub z_features: usize,
    pub a_features: usize,
    pub b_features: usize,
}

/// Dispatch dimensions for `silu(gate) * up` when gate/up are column-concatenated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SiluMulSplitF32Dispatch {
    pub batch_size: usize,
    pub features: usize,
}

/// Dispatch dimensions for Qwen linear-attention gated delta rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GatedDeltaF32Dispatch {
    pub seq_len: usize,
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
}

/// Dispatch dimensions for Qwen linear-attention gated-delta scalar gates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GatedDeltaParamsF32Dispatch {
    pub seq_len: usize,
    pub num_value_heads: usize,
}

/// Metal buffers for Qwen linear-attention gated delta recurrence.
#[derive(Clone, Copy)]
pub struct GatedDeltaF32Buffers<'buf, 'rt> {
    pub q: &'buf MetalBuffer<'rt>,
    pub k: &'buf MetalBuffer<'rt>,
    pub v: &'buf MetalBuffer<'rt>,
    pub a: &'buf MetalBuffer<'rt>,
    pub b: &'buf MetalBuffer<'rt>,
    pub a_log: &'buf MetalBuffer<'rt>,
    pub dt_bias: &'buf MetalBuffer<'rt>,
    pub output: &'buf MetalBuffer<'rt>,
}

/// Metal buffers for gated delta recurrence that also writes final state.
#[derive(Clone, Copy)]
pub struct GatedDeltaWithStateF32Buffers<'buf, 'rt> {
    pub q: &'buf MetalBuffer<'rt>,
    pub k: &'buf MetalBuffer<'rt>,
    pub v: &'buf MetalBuffer<'rt>,
    pub a: &'buf MetalBuffer<'rt>,
    pub b: &'buf MetalBuffer<'rt>,
    pub a_log: &'buf MetalBuffer<'rt>,
    pub dt_bias: &'buf MetalBuffer<'rt>,
    pub state: &'buf MetalBuffer<'rt>,
    pub output: &'buf MetalBuffer<'rt>,
}

/// Metal buffers for precomputed gated delta scalar parameters.
#[derive(Clone, Copy)]
pub struct GatedDeltaParamsF32Buffers<'buf, 'rt> {
    pub a: &'buf MetalBuffer<'rt>,
    pub b: &'buf MetalBuffer<'rt>,
    pub a_log: &'buf MetalBuffer<'rt>,
    pub dt_bias: &'buf MetalBuffer<'rt>,
    pub decay: &'buf MetalBuffer<'rt>,
    pub beta: &'buf MetalBuffer<'rt>,
}

/// Metal buffers for gated delta recurrence with precomputed gate parameters.
#[derive(Clone, Copy)]
pub struct GatedDeltaPrecomputedWithStateF32Buffers<'buf, 'rt> {
    pub q: &'buf MetalBuffer<'rt>,
    pub k: &'buf MetalBuffer<'rt>,
    pub v: &'buf MetalBuffer<'rt>,
    pub decay: &'buf MetalBuffer<'rt>,
    pub beta: &'buf MetalBuffer<'rt>,
    pub state: &'buf MetalBuffer<'rt>,
    pub output: &'buf MetalBuffer<'rt>,
}

/// Dispatch dimensions for one Qwen linear-attention gated delta decode step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GatedDeltaStepF32Dispatch {
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
}

/// Metal buffers for one Qwen linear-attention gated delta decode step.
#[derive(Clone, Copy)]
pub struct GatedDeltaStepF32Buffers<'buf, 'rt> {
    pub q: &'buf MetalBuffer<'rt>,
    pub k: &'buf MetalBuffer<'rt>,
    pub v: &'buf MetalBuffer<'rt>,
    pub a: &'buf MetalBuffer<'rt>,
    pub b: &'buf MetalBuffer<'rt>,
    pub a_log: &'buf MetalBuffer<'rt>,
    pub dt_bias: &'buf MetalBuffer<'rt>,
    pub state: &'buf MetalBuffer<'rt>,
    pub output: &'buf MetalBuffer<'rt>,
}

/// Dispatch dimensions for MLX-compatible non-traditional RoPE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeF32Dispatch {
    pub seq_len: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub theta: f32,
}

/// Metal buffers for fused Q/K RMSNorm followed by RoPE.
#[derive(Clone, Copy)]
pub struct QkRmsNormRopeF32Buffers<'buf, 'rt> {
    pub q_input: &'buf MetalBuffer<'rt>,
    pub k_input: &'buf MetalBuffer<'rt>,
    pub q_weight: &'buf MetalBuffer<'rt>,
    pub k_weight: &'buf MetalBuffer<'rt>,
    pub q_output: &'buf MetalBuffer<'rt>,
    pub k_output: &'buf MetalBuffer<'rt>,
}

/// Metal buffers for fused Q/K RMSNorm/RoPE with f32 and f16 outputs.
#[derive(Clone, Copy)]
pub struct QkRmsNormRopeF32F16Buffers<'buf, 'rt> {
    pub q_input: &'buf MetalBuffer<'rt>,
    pub k_input: &'buf MetalBuffer<'rt>,
    pub q_weight: &'buf MetalBuffer<'rt>,
    pub k_weight: &'buf MetalBuffer<'rt>,
    pub q_output: &'buf MetalBuffer<'rt>,
    pub k_output: &'buf MetalBuffer<'rt>,
    pub q_output_f16: &'buf MetalBuffer<'rt>,
    pub k_output_f16: &'buf MetalBuffer<'rt>,
}

/// Dispatch dimensions for fused Q/K RMSNorm followed by MLX-compatible RoPE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QkRmsNormRopeF32Dispatch {
    pub seq_len: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub theta: f32,
    pub epsilon: f32,
}

/// Dispatch dimensions for correctness-first causal attention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CausalAttentionF32Dispatch {
    pub seq_len: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

/// Dispatch dimensions for single-token decode attention over cached KV.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecodeAttentionF32Dispatch {
    pub kv_len: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl<'rt> CommandBatch<'rt> {
    pub(super) fn begin(runtime: &'rt MetalRuntime) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        call_native(|err| unsafe {
            sys::is_metal_command_batch_begin(
                runtime.as_raw(),
                &mut raw,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| RuntimeError::new("native Metal command batch begin returned null"))?;
        Ok(Self {
            raw: Some(raw),
            _runtime: PhantomData,
        })
    }

    /// Encode the smoke `scale_f32` kernel into this command batch.
    pub fn encode_scale_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        count: usize,
        scale: f32,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_scale_f32(
                raw,
                input.as_raw(),
                output.as_raw(),
                count,
                scale,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode f32-to-f16 conversion into this command batch.
    pub fn encode_f32_to_f16(
        &mut self,
        input: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        count: usize,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_f32_to_f16(
                raw,
                input.as_raw(),
                output.as_raw(),
                count,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Convert sequence-major f32 heads into head-major f16 storage.
    pub fn encode_f32_to_f16_head_major(
        &mut self,
        input: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_f32_to_f16_head_major(
                raw,
                input.as_raw(),
                output.as_raw(),
                seq_len,
                num_heads,
                head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode an f32 RMSNorm dispatch into this command batch.
    pub fn encode_rms_norm_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        rows: usize,
        hidden: usize,
        epsilon: f32,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_rms_norm_f32(
                raw,
                input.as_raw(),
                weight.as_raw(),
                output.as_raw(),
                rows,
                hidden,
                epsilon,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode an elementwise `silu(gate) * up` dispatch into this command batch.
    pub fn encode_silu_mul_f32(
        &mut self,
        gate: &MetalBuffer<'rt>,
        up: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        count: usize,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_silu_mul_f32(
                raw,
                gate.as_raw(),
                up.as_raw(),
                output.as_raw(),
                count,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode `silu(gate) * up` when gate/up are column-concatenated in one tensor.
    pub fn encode_silu_mul_split_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: SiluMulSplitF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_silu_mul_split_f32(
                raw,
                input.as_raw(),
                output.as_raw(),
                dispatch.batch_size,
                dispatch.features,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode an elementwise `sigmoid(gate) * value` dispatch into this command batch.
    pub fn encode_sigmoid_mul_f32(
        &mut self,
        gate: &MetalBuffer<'rt>,
        value: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        count: usize,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_sigmoid_mul_f32(
                raw,
                gate.as_raw(),
                value.as_raw(),
                output.as_raw(),
                count,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode a depthwise causal conv1d followed by SiLU activation.
    pub fn encode_depthwise_causal_conv1d_silu_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: DepthwiseConv1dF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_depthwise_causal_conv1d_silu_f32(
                raw,
                input.as_raw(),
                weight.as_raw(),
                output.as_raw(),
                dispatch.seq_len,
                dispatch.channels,
                dispatch.kernel_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode a single-token linear-attention conv history update followed by SiLU.
    pub fn encode_linear_attention_decode_conv1d_silu_f32(
        &mut self,
        current: &MetalBuffer<'rt>,
        history: &MetalBuffer<'rt>,
        weight: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearAttentionDecodeConv1dF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_attention_decode_conv1d_silu_f32(
                raw,
                current.as_raw(),
                history.as_raw(),
                weight.as_raw(),
                output.as_raw(),
                dispatch.channels,
                dispatch.kernel_dim,
                dispatch.history_len,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode q/k/v split for Qwen linear-attention blocks.
    pub fn encode_split_qkv_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        q: &MetalBuffer<'rt>,
        k: &MetalBuffer<'rt>,
        v: &MetalBuffer<'rt>,
        dispatch: SplitQkvF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_split_qkv_f32(
                raw,
                input.as_raw(),
                q.as_raw(),
                k.as_raw(),
                v.as_raw(),
                dispatch.seq_len,
                dispatch.num_key_heads,
                dispatch.num_value_heads,
                dispatch.key_head_dim,
                dispatch.value_head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode an elementwise f32 addition dispatch into this command batch.
    pub fn encode_add_f32(
        &mut self,
        left: &MetalBuffer<'rt>,
        right: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        count: usize,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_add_f32(
                raw,
                left.as_raw(),
                right.as_raw(),
                output.as_raw(),
                count,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode q/gate split for interleaved per-head `[q, gate]` blocks.
    pub fn encode_split_q_gate_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        q: &MetalBuffer<'rt>,
        gate: &MetalBuffer<'rt>,
        dispatch: SplitQGateF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_split_q_gate_f32(
                raw,
                input.as_raw(),
                q.as_raw(),
                gate.as_raw(),
                dispatch.batch_size,
                dispatch.num_heads,
                dispatch.head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode splitting concatenated full-attention q/k/v projections.
    pub fn encode_split_full_attention_qkv_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        q: &MetalBuffer<'rt>,
        k: &MetalBuffer<'rt>,
        v: &MetalBuffer<'rt>,
        dispatch: SplitFullAttentionQkvF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_split_full_attention_qkv_f32(
                raw,
                input.as_raw(),
                q.as_raw(),
                k.as_raw(),
                v.as_raw(),
                dispatch.seq_len,
                dispatch.q_features,
                dispatch.k_features,
                dispatch.v_features,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode splitting concatenated linear-attention qkv/z/a/b projections.
    pub fn encode_split_linear_attention_projections_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        qkv: &MetalBuffer<'rt>,
        z: &MetalBuffer<'rt>,
        a: &MetalBuffer<'rt>,
        b: &MetalBuffer<'rt>,
        dispatch: SplitLinearAttentionProjectionsF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_split_linear_attention_projections_f32(
                raw,
                input.as_raw(),
                qkv.as_raw(),
                z.as_raw(),
                a.as_raw(),
                b.as_raw(),
                dispatch.seq_len,
                dispatch.qkv_features,
                dispatch.z_features,
                dispatch.a_features,
                dispatch.b_features,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode Qwen linear-attention gated delta recurrence.
    pub fn encode_gated_delta_f32(
        &mut self,
        buffers: GatedDeltaF32Buffers<'_, 'rt>,
        dispatch: GatedDeltaF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_gated_delta_f32(
                raw,
                buffers.q.as_raw(),
                buffers.k.as_raw(),
                buffers.v.as_raw(),
                buffers.a.as_raw(),
                buffers.b.as_raw(),
                buffers.a_log.as_raw(),
                buffers.dt_bias.as_raw(),
                buffers.output.as_raw(),
                dispatch.seq_len,
                dispatch.num_key_heads,
                dispatch.num_value_heads,
                dispatch.key_head_dim,
                dispatch.value_head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode gated delta recurrence and write the final recurrent state.
    pub fn encode_gated_delta_with_state_f32(
        &mut self,
        buffers: GatedDeltaWithStateF32Buffers<'_, 'rt>,
        dispatch: GatedDeltaF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_gated_delta_with_state_f32(
                raw,
                buffers.q.as_raw(),
                buffers.k.as_raw(),
                buffers.v.as_raw(),
                buffers.a.as_raw(),
                buffers.b.as_raw(),
                buffers.a_log.as_raw(),
                buffers.dt_bias.as_raw(),
                buffers.state.as_raw(),
                buffers.output.as_raw(),
                dispatch.seq_len,
                dispatch.num_key_heads,
                dispatch.num_value_heads,
                dispatch.key_head_dim,
                dispatch.value_head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode precomputed scalar decay and beta gates for gated delta recurrence.
    pub fn encode_gated_delta_params_f32(
        &mut self,
        buffers: GatedDeltaParamsF32Buffers<'_, 'rt>,
        dispatch: GatedDeltaParamsF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_gated_delta_params_f32(
                raw,
                buffers.a.as_raw(),
                buffers.b.as_raw(),
                buffers.a_log.as_raw(),
                buffers.dt_bias.as_raw(),
                buffers.decay.as_raw(),
                buffers.beta.as_raw(),
                dispatch.seq_len,
                dispatch.num_value_heads,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode gated delta recurrence with precomputed scalar gates.
    pub fn encode_gated_delta_with_state_precomputed_f32(
        &mut self,
        buffers: GatedDeltaPrecomputedWithStateF32Buffers<'_, 'rt>,
        dispatch: GatedDeltaF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_gated_delta_with_state_precomputed_f32(
                raw,
                buffers.q.as_raw(),
                buffers.k.as_raw(),
                buffers.v.as_raw(),
                buffers.decay.as_raw(),
                buffers.beta.as_raw(),
                buffers.state.as_raw(),
                buffers.output.as_raw(),
                dispatch.seq_len,
                dispatch.num_key_heads,
                dispatch.num_value_heads,
                dispatch.key_head_dim,
                dispatch.value_head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode one Qwen linear-attention gated delta decode step.
    pub fn encode_gated_delta_step_f32(
        &mut self,
        buffers: GatedDeltaStepF32Buffers<'_, 'rt>,
        dispatch: GatedDeltaStepF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_gated_delta_step_f32(
                raw,
                buffers.q.as_raw(),
                buffers.k.as_raw(),
                buffers.v.as_raw(),
                buffers.a.as_raw(),
                buffers.b.as_raw(),
                buffers.a_log.as_raw(),
                buffers.dt_bias.as_raw(),
                buffers.state.as_raw(),
                buffers.output.as_raw(),
                dispatch.num_key_heads,
                dispatch.num_value_heads,
                dispatch.key_head_dim,
                dispatch.value_head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode MLX-compatible non-traditional RoPE.
    pub fn encode_rope_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: RopeF32Dispatch,
        position_offset: usize,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_rope_f32(
                raw,
                input.as_raw(),
                output.as_raw(),
                dispatch.seq_len,
                dispatch.num_heads,
                dispatch.head_dim,
                dispatch.rotary_dim,
                dispatch.theta,
                position_offset,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode fused Q/K RMSNorm followed by MLX-compatible non-traditional RoPE.
    pub fn encode_qk_rms_norm_rope_f32(
        &mut self,
        buffers: QkRmsNormRopeF32Buffers<'_, 'rt>,
        dispatch: QkRmsNormRopeF32Dispatch,
        position_offset: usize,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_qk_rms_norm_rope_f32(
                raw,
                buffers.q_input.as_raw(),
                buffers.k_input.as_raw(),
                buffers.q_weight.as_raw(),
                buffers.k_weight.as_raw(),
                buffers.q_output.as_raw(),
                buffers.k_output.as_raw(),
                dispatch.seq_len,
                dispatch.num_attention_heads,
                dispatch.num_key_value_heads,
                dispatch.head_dim,
                dispatch.rotary_dim,
                dispatch.theta,
                dispatch.epsilon,
                position_offset,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode fused Q/K RMSNorm/RoPE with both f32 and f16 outputs.
    pub fn encode_qk_rms_norm_rope_f32_f16(
        &mut self,
        buffers: QkRmsNormRopeF32F16Buffers<'_, 'rt>,
        dispatch: QkRmsNormRopeF32Dispatch,
        position_offset: usize,
        f16_head_major: bool,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_qk_rms_norm_rope_f32_f16(
                raw,
                buffers.q_input.as_raw(),
                buffers.k_input.as_raw(),
                buffers.q_weight.as_raw(),
                buffers.k_weight.as_raw(),
                buffers.q_output.as_raw(),
                buffers.k_output.as_raw(),
                buffers.q_output_f16.as_raw(),
                buffers.k_output_f16.as_raw(),
                dispatch.seq_len,
                dispatch.num_attention_heads,
                dispatch.num_key_value_heads,
                dispatch.head_dim,
                dispatch.rotary_dim,
                dispatch.theta,
                dispatch.epsilon,
                position_offset,
                i32::from(f16_head_major),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode an f32 device-to-device copy.
    pub fn encode_copy_f32(
        &mut self,
        source: &MetalBuffer<'rt>,
        destination: &MetalBuffer<'rt>,
        source_element_offset: usize,
        destination_element_offset: usize,
        count: usize,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_copy_f32(
                raw,
                source.as_raw(),
                destination.as_raw(),
                source_element_offset,
                destination_element_offset,
                count,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode correctness-first causal scaled dot-product attention.
    pub fn encode_causal_attention_f32(
        &mut self,
        q: &MetalBuffer<'rt>,
        k: &MetalBuffer<'rt>,
        v: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: CausalAttentionF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_causal_attention_f32(
                raw,
                q.as_raw(),
                k.as_raw(),
                v.as_raw(),
                output.as_raw(),
                dispatch.seq_len,
                dispatch.num_heads,
                dispatch.num_kv_heads,
                dispatch.head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode f16-input causal scaled dot-product attention with f32 output.
    pub fn encode_causal_attention_f16_f32(
        &mut self,
        q: &MetalBuffer<'rt>,
        k: &MetalBuffer<'rt>,
        v: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: CausalAttentionF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_causal_attention_f16_f32(
                raw,
                q.as_raw(),
                k.as_raw(),
                v.as_raw(),
                output.as_raw(),
                dispatch.seq_len,
                dispatch.num_heads,
                dispatch.num_kv_heads,
                dispatch.head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode native f16-input GQA causal scaled dot-product attention with f32 output.
    pub fn encode_causal_attention_f16_native_f32(
        &mut self,
        q: &MetalBuffer<'rt>,
        k: &MetalBuffer<'rt>,
        v: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: CausalAttentionF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_causal_attention_f16_native_f32(
                raw,
                q.as_raw(),
                k.as_raw(),
                v.as_raw(),
                output.as_raw(),
                dispatch.seq_len,
                dispatch.num_heads,
                dispatch.num_kv_heads,
                dispatch.head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode tiled-MMA f16-input GQA causal attention with f32 output.
    pub fn encode_causal_attention_f16_flash_f32(
        &mut self,
        q: &MetalBuffer<'rt>,
        k: &MetalBuffer<'rt>,
        v: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: CausalAttentionF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_causal_attention_f16_flash_f32(
                raw,
                q.as_raw(),
                k.as_raw(),
                v.as_raw(),
                output.as_raw(),
                dispatch.seq_len,
                dispatch.num_heads,
                dispatch.num_kv_heads,
                dispatch.head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode correctness-first single-token decode attention.
    pub fn encode_decode_attention_f32(
        &mut self,
        q: &MetalBuffer<'rt>,
        k: &MetalBuffer<'rt>,
        v: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: DecodeAttentionF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_decode_attention_f32(
                raw,
                q.as_raw(),
                k.as_raw(),
                v.as_raw(),
                output.as_raw(),
                dispatch.kv_len,
                dispatch.num_heads,
                dispatch.num_kv_heads,
                dispatch.head_dim,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode an f32 linear projection dispatch into this command batch.
    pub fn encode_linear_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalBuffer<'rt>,
        bias: Option<&MetalBuffer<'rt>>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearF32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        let (bias_raw, has_bias) =
            bias.map_or((std::ptr::null_mut(), 0), |bias| (bias.as_raw(), 1));
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_f32(
                raw,
                input.as_raw(),
                weight.as_raw(),
                bias_raw,
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                has_bias,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode a fused f32 input by group-wise q4 weight projection.
    pub fn encode_linear_q4_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        bias: Option<&MetalBuffer<'rt>>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearQ4F32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        let (bias_raw, has_bias) =
            bias.map_or((std::ptr::null_mut(), 0), |bias| (bias.as_raw(), 1));
        let packed_values = weight.packed_values()?;
        let scales = weight.scales()?;
        let biases = weight.biases()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f32(
                raw,
                input.as_raw(),
                packed_values.as_raw(),
                scales.as_raw(),
                biases.as_raw(),
                bias_raw,
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                dispatch.group_size,
                dispatch.groups_per_row,
                has_bias,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode a large-batch q4 projection using the dequantized f16 weight cache.
    pub fn encode_linear_q4_f16_cache_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        bias: Option<&MetalBuffer<'rt>>,
        residual: Option<&MetalBuffer<'rt>>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearQ4F32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        let (bias_raw, has_bias) =
            bias.map_or((std::ptr::null_mut(), 0), |bias| (bias.as_raw(), 1));
        let (residual_raw, has_residual) =
            residual.map_or((std::ptr::null_mut(), 0), |residual| (residual.as_raw(), 1));
        let f16_values = weight.f16_values()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f16_cache_f32(
                raw,
                input.as_raw(),
                f16_values.as_raw(),
                bias_raw,
                residual_raw,
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                has_bias,
                has_residual,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode a large-batch q4 projection through MPSMatrix using the f16 weight cache.
    pub fn encode_linear_q4_f16_mps_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearQ4F32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        let f16_values = weight.f16_values()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f16_mps_f32(
                raw,
                input.as_raw(),
                f16_values.as_raw(),
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode a large-batch projection through MPSMatrix using a concatenated f16 weight.
    pub fn encode_linear_f16_mps_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4F16ConcatMatrix<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearF16F32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f16_mps_f32(
                raw,
                input.as_raw(),
                weight.f16_values().as_raw(),
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode a large-batch projection through MPSMatrix using f16 input and q4 f16 weight cache.
    pub fn encode_linear_q4_f16_input_mps_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearF16F32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        let f16_values = weight.f16_values()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_f16_mps_f32(
                raw,
                input.as_raw(),
                f16_values.as_raw(),
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode a large-batch projection through MPSMatrix using f16 input and concat f16 weight.
    pub fn encode_linear_f16_input_mps_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4F16ConcatMatrix<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearF16F32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_f16_mps_f32(
                raw,
                input.as_raw(),
                weight.f16_values().as_raw(),
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode the MLX-style qmv_fast group64 q4 projection kernel.
    pub fn encode_linear_q4_f32_qmv_fast(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        bias: Option<&MetalBuffer<'rt>>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearQ4F32Dispatch,
    ) -> Result<&mut Self> {
        if bias.is_some() {
            return Err(RuntimeError::new("qmv_fast linear_q4 does not support dense bias").into());
        }
        if dispatch.group_size != 64 {
            return Err(RuntimeError::new(format!(
                "qmv_fast linear_q4 requires group_size 64, got {}",
                dispatch.group_size
            ))
            .into());
        }
        if !dispatch.in_features.is_multiple_of(512) {
            return Err(RuntimeError::new(format!(
                "qmv_fast linear_q4 requires in_features divisible by 512, got {}",
                dispatch.in_features
            ))
            .into());
        }
        if !dispatch.out_features.is_multiple_of(16) {
            return Err(RuntimeError::new(format!(
                "qmv_fast linear_q4 requires out_features divisible by 16, got {}",
                dispatch.out_features
            ))
            .into());
        }
        let raw = self.raw()?;
        let (bias_raw, has_bias) =
            bias.map_or((std::ptr::null_mut(), 0), |bias| (bias.as_raw(), 1));
        let packed_values = weight.packed_values()?;
        let scales = weight.scales()?;
        let biases = weight.biases()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f32_qmv_fast(
                raw,
                input.as_raw(),
                packed_values.as_raw(),
                scales.as_raw(),
                biases.as_raw(),
                bias_raw,
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                dispatch.groups_per_row,
                has_bias,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode qmv_fast q4 projection and add a same-shaped residual before writing output.
    pub fn encode_linear_q4_f32_qmv_fast_residual(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        residual: &MetalBuffer<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearQ4F32Dispatch,
    ) -> Result<&mut Self> {
        if dispatch.group_size != 64 {
            return Err(RuntimeError::new(format!(
                "qmv_fast residual linear_q4 requires group_size 64, got {}",
                dispatch.group_size
            ))
            .into());
        }
        if !dispatch.in_features.is_multiple_of(512) {
            return Err(RuntimeError::new(format!(
                "qmv_fast residual linear_q4 requires in_features divisible by 512, got {}",
                dispatch.in_features
            ))
            .into());
        }
        if !dispatch.out_features.is_multiple_of(16) {
            return Err(RuntimeError::new(format!(
                "qmv_fast residual linear_q4 requires out_features divisible by 16, got {}",
                dispatch.out_features
            ))
            .into());
        }
        let raw = self.raw()?;
        let packed_values = weight.packed_values()?;
        let scales = weight.scales()?;
        let biases = weight.biases()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f32_qmv_fast_residual(
                raw,
                input.as_raw(),
                packed_values.as_raw(),
                scales.as_raw(),
                biases.as_raw(),
                residual.as_raw(),
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                dispatch.groups_per_row,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode the batch-4 MLX-style qmv_fast group64 q4 projection kernel.
    pub fn encode_linear_q4_f32_qmv_fast_b4(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        bias: Option<&MetalBuffer<'rt>>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearQ4F32Dispatch,
    ) -> Result<&mut Self> {
        if bias.is_some() {
            return Err(
                RuntimeError::new("qmv_fast_b4 linear_q4 does not support dense bias").into(),
            );
        }
        if dispatch.batch_size != 4 {
            return Err(RuntimeError::new(format!(
                "qmv_fast_b4 linear_q4 requires batch_size 4, got {}",
                dispatch.batch_size
            ))
            .into());
        }
        if dispatch.group_size != 64 {
            return Err(RuntimeError::new(format!(
                "qmv_fast_b4 linear_q4 requires group_size 64, got {}",
                dispatch.group_size
            ))
            .into());
        }
        if !dispatch.in_features.is_multiple_of(512) {
            return Err(RuntimeError::new(format!(
                "qmv_fast_b4 linear_q4 requires in_features divisible by 512, got {}",
                dispatch.in_features
            ))
            .into());
        }
        if !dispatch.out_features.is_multiple_of(8) {
            return Err(RuntimeError::new(format!(
                "qmv_fast_b4 linear_q4 requires out_features divisible by 8, got {}",
                dispatch.out_features
            ))
            .into());
        }
        let raw = self.raw()?;
        let (bias_raw, has_bias) =
            bias.map_or((std::ptr::null_mut(), 0), |bias| (bias.as_raw(), 1));
        let packed_values = weight.packed_values()?;
        let scales = weight.scales()?;
        let biases = weight.biases()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f32_qmv_fast_b4(
                raw,
                input.as_raw(),
                packed_values.as_raw(),
                scales.as_raw(),
                biases.as_raw(),
                bias_raw,
                output.as_raw(),
                dispatch.in_features,
                dispatch.out_features,
                dispatch.groups_per_row,
                has_bias,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode the batch-4 qmv_fast kernel that shares each weight tile across row pairs.
    pub fn encode_linear_q4_f32_qmv_fast_b2(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        bias: Option<&MetalBuffer<'rt>>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearQ4F32Dispatch,
    ) -> Result<&mut Self> {
        if bias.is_some() {
            return Err(
                RuntimeError::new("qmv_fast_b2 linear_q4 does not support dense bias").into(),
            );
        }
        if dispatch.batch_size != 4 {
            return Err(RuntimeError::new(format!(
                "qmv_fast_b2 linear_q4 requires batch_size 4, got {}",
                dispatch.batch_size
            ))
            .into());
        }
        if dispatch.group_size != 64 {
            return Err(RuntimeError::new(format!(
                "qmv_fast_b2 linear_q4 requires group_size 64, got {}",
                dispatch.group_size
            ))
            .into());
        }
        if !dispatch.in_features.is_multiple_of(512) {
            return Err(RuntimeError::new(format!(
                "qmv_fast_b2 linear_q4 requires in_features divisible by 512, got {}",
                dispatch.in_features
            ))
            .into());
        }
        if !dispatch.out_features.is_multiple_of(8) {
            return Err(RuntimeError::new(format!(
                "qmv_fast_b2 linear_q4 requires out_features divisible by 8, got {}",
                dispatch.out_features
            ))
            .into());
        }
        let raw = self.raw()?;
        let (bias_raw, has_bias) =
            bias.map_or((std::ptr::null_mut(), 0), |bias| (bias.as_raw(), 1));
        let packed_values = weight.packed_values()?;
        let scales = weight.scales()?;
        let biases = weight.biases()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f32_qmv_fast_b2(
                raw,
                input.as_raw(),
                packed_values.as_raw(),
                scales.as_raw(),
                biases.as_raw(),
                bias_raw,
                output.as_raw(),
                dispatch.in_features,
                dispatch.out_features,
                dispatch.groups_per_row,
                has_bias,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode split-K partials for the MLX-style qmv_fast group64 q4 projection.
    pub fn encode_linear_q4_f32_qmv_fast_splitk(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        partial_output: &MetalBuffer<'rt>,
        dispatch: LinearQ4F32Dispatch,
        split_count: usize,
    ) -> Result<&mut Self> {
        validate_qmv_fast_splitk_dispatch(dispatch, split_count)?;
        let raw = self.raw()?;
        let packed_values = weight.packed_values()?;
        let scales = weight.scales()?;
        let biases = weight.biases()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f32_qmv_fast_splitk(
                raw,
                input.as_raw(),
                packed_values.as_raw(),
                scales.as_raw(),
                biases.as_raw(),
                partial_output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                dispatch.groups_per_row,
                split_count,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Reduce split-K qmv_fast partials and optionally add a dense bias.
    pub fn encode_linear_q4_f32_qmv_fast_splitk_reduce(
        &mut self,
        partial_output: &MetalBuffer<'rt>,
        bias: Option<&MetalBuffer<'rt>>,
        output: &MetalBuffer<'rt>,
        batch_size: usize,
        out_features: usize,
        split_count: usize,
    ) -> Result<&mut Self> {
        if bias.is_some() {
            return Err(
                RuntimeError::new("qmv_fast split-K reduce does not support dense bias").into(),
            );
        }
        let raw = self.raw()?;
        let (bias_raw, has_bias) =
            bias.map_or((std::ptr::null_mut(), 0), |bias| (bias.as_raw(), 1));
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f32_qmv_fast_splitk_reduce(
                raw,
                partial_output.as_raw(),
                bias_raw,
                output.as_raw(),
                batch_size,
                out_features,
                split_count,
                has_bias,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode the group64 optimized q4 projection kernel.
    pub fn encode_linear_q4_f32_optimized(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        input_group_sums: &MetalBuffer<'rt>,
        bias: Option<&MetalBuffer<'rt>>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearQ4F32Dispatch,
    ) -> Result<&mut Self> {
        if dispatch.group_size != 64 {
            return Err(RuntimeError::new(format!(
                "optimized linear_q4 requires group_size 64, got {}",
                dispatch.group_size
            ))
            .into());
        }
        let raw = self.raw()?;
        let (bias_raw, has_bias) =
            bias.map_or((std::ptr::null_mut(), 0), |bias| (bias.as_raw(), 1));
        let packed_values = weight.packed_values()?;
        let scales = weight.scales()?;
        let biases = weight.biases()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f32_tiled_group64(
                raw,
                input.as_raw(),
                packed_values.as_raw(),
                scales.as_raw(),
                biases.as_raw(),
                bias_raw,
                input_group_sums.as_raw(),
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                dispatch.groups_per_row,
                has_bias,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode input group sums used by the optimized affine q4 projection.
    pub fn encode_q4_input_group_sums_f32(
        &mut self,
        input: &MetalBuffer<'rt>,
        group_sums: &MetalBuffer<'rt>,
        batch_size: usize,
        in_features: usize,
        groups_per_row: usize,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_q4_input_group_sums_f32(
                raw,
                input.as_raw(),
                group_sums.as_raw(),
                batch_size,
                in_features,
                groups_per_row,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode the group64 q4 projection through simdgroup matrix multiply.
    pub fn encode_linear_q4_f32_mma(
        &mut self,
        input: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        bias: Option<&MetalBuffer<'rt>>,
        output: &MetalBuffer<'rt>,
        dispatch: LinearQ4F32Dispatch,
    ) -> Result<&mut Self> {
        if dispatch.group_size != 64 {
            return Err(RuntimeError::new(format!(
                "mma linear_q4 requires group_size 64, got {}",
                dispatch.group_size
            ))
            .into());
        }
        let raw = self.raw()?;
        let (bias_raw, has_bias) =
            bias.map_or((std::ptr::null_mut(), 0), |bias| (bias.as_raw(), 1));
        let packed_values = weight.packed_values()?;
        let scales = weight.scales()?;
        let biases = weight.biases()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_linear_q4_f32_mma_group64(
                raw,
                input.as_raw(),
                packed_values.as_raw(),
                scales.as_raw(),
                biases.as_raw(),
                bias_raw,
                output.as_raw(),
                dispatch.batch_size,
                dispatch.in_features,
                dispatch.out_features,
                dispatch.groups_per_row,
                has_bias,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Encode a fused q4 embedding row gather.
    pub fn encode_embedding_q4_f32(
        &mut self,
        token_ids: &MetalBuffer<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        output: &MetalBuffer<'rt>,
        dispatch: EmbeddingQ4F32Dispatch,
    ) -> Result<&mut Self> {
        let raw = self.raw()?;
        let packed_values = weight.packed_values()?;
        let scales = weight.scales()?;
        let biases = weight.biases()?;
        call_native(|err| unsafe {
            sys::is_metal_command_batch_encode_embedding_q4_f32(
                raw,
                token_ids.as_raw(),
                packed_values.as_raw(),
                scales.as_raw(),
                biases.as_raw(),
                output.as_raw(),
                dispatch.token_count,
                dispatch.vocab_size,
                dispatch.hidden_size,
                dispatch.group_size,
                dispatch.groups_per_row,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Ok(self)
    }

    /// Commit this command batch and wait until completion.
    pub fn commit_and_wait(mut self) -> Result<()> {
        let raw = self.raw.take().ok_or_else(|| {
            RuntimeError::new("cannot commit a command batch after it has been consumed")
        })?;
        let result = call_native(|err| unsafe {
            sys::is_metal_command_batch_commit_and_wait(
                raw.as_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        });
        unsafe {
            sys::is_metal_command_batch_destroy(raw.as_ptr());
        }
        result
    }

    fn raw(&self) -> Result<*mut sys::IsMetalCommandBatch> {
        self.raw
            .map(NonNull::as_ptr)
            .ok_or_else(|| RuntimeError::new("command batch has already been consumed").into())
    }
}

impl Drop for CommandBatch<'_> {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            unsafe {
                sys::is_metal_command_batch_destroy(raw.as_ptr());
            }
        }
    }
}

fn validate_qmv_fast_splitk_dispatch(
    dispatch: LinearQ4F32Dispatch,
    split_count: usize,
) -> Result<()> {
    if split_count == 0 {
        return Err(RuntimeError::new("qmv_fast split_count must be > 0").into());
    }
    if dispatch.group_size != 64 {
        return Err(RuntimeError::new(format!(
            "qmv_fast split-K linear_q4 requires group_size 64, got {}",
            dispatch.group_size
        ))
        .into());
    }
    if !dispatch.in_features.is_multiple_of(512) {
        return Err(RuntimeError::new(format!(
            "qmv_fast split-K linear_q4 requires in_features divisible by 512, got {}",
            dispatch.in_features
        ))
        .into());
    }
    if !dispatch.out_features.is_multiple_of(8) {
        return Err(RuntimeError::new(format!(
            "qmv_fast split-K linear_q4 requires out_features divisible by 8, got {}",
            dispatch.out_features
        ))
        .into());
    }
    let block_count = dispatch.in_features / 512;
    if !block_count.is_multiple_of(split_count) {
        return Err(RuntimeError::new(format!(
            "qmv_fast split-K block_count {block_count} must be divisible by split_count {split_count}"
        ))
        .into());
    }
    Ok(())
}
