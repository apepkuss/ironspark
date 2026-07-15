//! Metal backend.

mod buffer;
mod cache;
mod command;
mod q4;
mod sys;

use std::ptr::NonNull;
use std::time::{Duration, Instant};

use crate::dtype::DType;
use crate::error::RuntimeError;
use crate::quant::Q4AffineMatrix;
use crate::tensor::{Shape, Tensor};
use crate::Result;

pub use buffer::MetalBuffer;
pub use cache::MetalF32KvCache;
pub use command::{
    CausalAttentionF32Dispatch, CommandBatch, DecodeAttentionF32Dispatch,
    DepthwiseConv1dF32Dispatch, EmbeddingQ4F32Dispatch, GatedDeltaF32Buffers,
    GatedDeltaF32Dispatch, GatedDeltaParamsF32Buffers, GatedDeltaParamsF32Dispatch,
    GatedDeltaPrecomputedWithStateF32Buffers, GatedDeltaStepF32Buffers, GatedDeltaStepF32Dispatch,
    GatedDeltaWithStateF32Buffers, LinearAttentionDecodeConv1dF32Dispatch, LinearF16F32Dispatch,
    LinearF32Dispatch, LinearQ4F32Dispatch, QkRmsNormRopeF32Buffers, QkRmsNormRopeF32Dispatch,
    QkRmsNormRopeF32F16Buffers, RopeF32Dispatch, SiluMulSplitF32Dispatch,
    SplitFullAttentionQkvF32Dispatch, SplitLinearAttentionProjectionsF32Dispatch,
    SplitQGateF32Dispatch, SplitQkvF32Dispatch,
};
pub use q4::{MetalQ4AffineMatrix, MetalQ4F16ConcatMatrix};

const SMOKE_SOURCE: &str = concat!(
    include_str!("native/smoke.metal"),
    "\n",
    include_str!("native/flash_nax.metal")
);
pub(super) const ERROR_BUFFER_LEN: usize = 1024;
const MAX_GATED_DELTA_KEY_HEAD_DIM: usize = 256;
const FLASH_CAUSAL_ATTENTION_HEAD_DIM: usize = 256;
const FLASH_CAUSAL_ATTENTION_GQA_FACTOR: usize = 4;

/// Safe owner for the native Metal runtime.
pub struct MetalRuntime {
    raw: NonNull<sys::IsMetalRuntime>,
}

/// Tensor inputs for Qwen linear-attention gated delta recurrence.
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaF32Inputs<'tensor, 'rt> {
    pub q: &'tensor Tensor<'rt>,
    pub k: &'tensor Tensor<'rt>,
    pub v: &'tensor Tensor<'rt>,
    pub a: &'tensor Tensor<'rt>,
    pub b: &'tensor Tensor<'rt>,
    pub a_log: &'tensor Tensor<'rt>,
    pub dt_bias: &'tensor Tensor<'rt>,
}

/// Tensor inputs for gated delta recurrence that also writes final state.
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaWithStateF32Inputs<'tensor, 'rt> {
    pub q: &'tensor Tensor<'rt>,
    pub k: &'tensor Tensor<'rt>,
    pub v: &'tensor Tensor<'rt>,
    pub a: &'tensor Tensor<'rt>,
    pub b: &'tensor Tensor<'rt>,
    pub a_log: &'tensor Tensor<'rt>,
    pub dt_bias: &'tensor Tensor<'rt>,
    pub state: &'tensor Tensor<'rt>,
}

/// Tensor inputs for one Qwen linear-attention gated delta decode step.
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaStepF32Inputs<'tensor, 'rt> {
    pub q: &'tensor Tensor<'rt>,
    pub k: &'tensor Tensor<'rt>,
    pub v: &'tensor Tensor<'rt>,
    pub a: &'tensor Tensor<'rt>,
    pub b: &'tensor Tensor<'rt>,
    pub a_log: &'tensor Tensor<'rt>,
    pub dt_bias: &'tensor Tensor<'rt>,
    pub state: &'tensor Tensor<'rt>,
}

/// Tensor inputs for one f32 RMSNorm dispatch in a command batch.
#[derive(Clone, Copy, Debug)]
pub struct RmsNormF32Input<'tensor, 'rt> {
    pub input: &'tensor Tensor<'rt>,
    pub weight: &'tensor Tensor<'rt>,
    pub epsilon: f32,
}

/// Shape and numerical parameters for a Qwen full-attention q4 block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FullAttentionQ4F32Dispatch {
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_epsilon: f32,
}

/// Device-resident weights for the attention/residual half of a Qwen full-attention block.
#[derive(Clone, Copy)]
pub struct FullAttentionQ4F32CoreWeights<'tensor, 'rt> {
    pub q_proj: &'tensor MetalQ4AffineMatrix<'rt>,
    pub k_proj: &'tensor MetalQ4AffineMatrix<'rt>,
    pub v_proj: &'tensor MetalQ4AffineMatrix<'rt>,
    pub qkv_proj: Option<&'tensor MetalQ4F16ConcatMatrix<'rt>>,
    pub o_proj: &'tensor MetalQ4AffineMatrix<'rt>,
    pub input_layernorm_weight: &'tensor Tensor<'rt>,
    pub q_norm_weight: &'tensor Tensor<'rt>,
    pub k_norm_weight: &'tensor Tensor<'rt>,
}

/// Device-resident weights for a complete Qwen full-attention transformer block.
#[derive(Clone, Copy)]
pub struct FullAttentionQ4F32BlockWeights<'tensor, 'rt> {
    pub core: FullAttentionQ4F32CoreWeights<'tensor, 'rt>,
    pub post_attention_layernorm_weight: &'tensor Tensor<'rt>,
    pub mlp_gate_proj: &'tensor MetalQ4AffineMatrix<'rt>,
    pub mlp_up_proj: &'tensor MetalQ4AffineMatrix<'rt>,
    pub mlp_gate_up_proj: Option<&'tensor MetalQ4F16ConcatMatrix<'rt>>,
    pub mlp_down_proj: &'tensor MetalQ4AffineMatrix<'rt>,
}

/// Shape and numerical parameters for a Qwen linear-attention q4 block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearAttentionQ4F32Dispatch {
    pub hidden_size: usize,
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub qkv_features: usize,
    pub value_features: usize,
    pub conv_kernel_dim: usize,
    pub rms_norm_epsilon: f32,
}

/// Device-resident weights for a complete Qwen linear-attention transformer block.
#[derive(Clone, Copy)]
pub struct LinearAttentionQ4F32BlockWeights<'tensor, 'rt> {
    pub in_proj_qkv: &'tensor MetalQ4AffineMatrix<'rt>,
    pub in_proj_z: &'tensor MetalQ4AffineMatrix<'rt>,
    pub in_proj_a: &'tensor MetalQ4AffineMatrix<'rt>,
    pub in_proj_b: &'tensor MetalQ4AffineMatrix<'rt>,
    pub in_proj_concat: Option<&'tensor MetalQ4F16ConcatMatrix<'rt>>,
    pub out_proj: &'tensor MetalQ4AffineMatrix<'rt>,
    pub mlp_gate_proj: &'tensor MetalQ4AffineMatrix<'rt>,
    pub mlp_up_proj: &'tensor MetalQ4AffineMatrix<'rt>,
    pub mlp_gate_up_proj: Option<&'tensor MetalQ4F16ConcatMatrix<'rt>>,
    pub mlp_down_proj: &'tensor MetalQ4AffineMatrix<'rt>,
    pub input_layernorm_weight: &'tensor Tensor<'rt>,
    pub post_attention_layernorm_weight: &'tensor Tensor<'rt>,
    pub a_log: &'tensor Tensor<'rt>,
    pub conv1d_weight: &'tensor Tensor<'rt>,
    pub dt_bias: &'tensor Tensor<'rt>,
    pub linear_attn_norm_weight: &'tensor Tensor<'rt>,
    pub q_norm_weight: &'tensor Tensor<'rt>,
    pub k_norm_weight: &'tensor Tensor<'rt>,
}

/// Inputs for encoding q4 token embedding into an existing command batch.
#[derive(Clone, Copy)]
pub struct EmbeddingQ4F32EncodeInputs<'tensor, 'rt> {
    pub token_ids: &'tensor MetalBuffer<'rt>,
    pub weight: &'tensor MetalQ4AffineMatrix<'rt>,
    pub output: &'tensor Tensor<'rt>,
    pub dispatch: EmbeddingQ4F32Dispatch,
}

/// Inputs for encoding one full-attention prefill block into an existing command batch.
#[derive(Clone, Copy)]
pub struct FullAttentionQ4F32PrefillEncodeInputs<'tensor, 'rt> {
    pub input: &'tensor Tensor<'rt>,
    pub output: &'tensor Tensor<'rt>,
    pub weights: FullAttentionQ4F32BlockWeights<'tensor, 'rt>,
    pub cache: &'tensor MetalF32KvCache<'rt>,
    pub dispatch: FullAttentionQ4F32Dispatch,
    pub scratch: &'tensor FullAttentionQ4F32Scratch<'rt>,
}

/// Inputs for encoding one linear-attention prefill block into an existing command batch.
#[derive(Clone, Copy)]
pub struct LinearAttentionQ4F32PrefillEncodeInputs<'tensor, 'rt> {
    pub input: &'tensor Tensor<'rt>,
    pub output: &'tensor Tensor<'rt>,
    pub weights: LinearAttentionQ4F32BlockWeights<'tensor, 'rt>,
    pub recurrent_state: &'tensor Tensor<'rt>,
    pub conv_history: &'tensor Tensor<'rt>,
    pub dispatch: LinearAttentionQ4F32Dispatch,
    pub scratch: &'tensor LinearAttentionQ4F32PrefillScratch<'rt>,
}

/// One measured stage from a Qwen linear-attention q4 prefill profile.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearAttentionQ4F32PrefillProfileStep {
    pub name: &'static str,
    pub elapsed: Duration,
}

/// Stage timings for a Qwen linear-attention q4 prefill block.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearAttentionQ4F32PrefillProfile {
    pub steps: Vec<LinearAttentionQ4F32PrefillProfileStep>,
}

impl LinearAttentionQ4F32PrefillProfile {
    pub fn total_elapsed(&self) -> Duration {
        self.steps.iter().map(|step| step.elapsed).sum::<Duration>()
    }
}

/// One measured stage from a Qwen full-attention q4 prefill profile.
#[derive(Clone, Debug, PartialEq)]
pub struct FullAttentionQ4F32PrefillProfileStep {
    pub name: &'static str,
    pub elapsed: Duration,
}

/// Stage timings for a Qwen full-attention q4 prefill block.
#[derive(Clone, Debug, PartialEq)]
pub struct FullAttentionQ4F32PrefillProfile {
    pub steps: Vec<FullAttentionQ4F32PrefillProfileStep>,
}

impl FullAttentionQ4F32PrefillProfile {
    pub fn total_elapsed(&self) -> Duration {
        self.steps.iter().map(|step| step.elapsed).sum::<Duration>()
    }
}

/// Inputs for encoding one full-attention decode block into an existing command batch.
#[derive(Clone, Copy)]
pub struct FullAttentionQ4F32DecodeEncodeInputs<'tensor, 'rt> {
    pub input: &'tensor Tensor<'rt>,
    pub output: &'tensor Tensor<'rt>,
    pub weights: FullAttentionQ4F32BlockWeights<'tensor, 'rt>,
    pub cache: &'tensor MetalF32KvCache<'rt>,
    pub dispatch: FullAttentionQ4F32Dispatch,
    pub scratch: &'tensor FullAttentionQ4F32DecodeScratch<'rt>,
}

/// Inputs for encoding one linear-attention decode block into an existing command batch.
#[derive(Clone, Copy)]
pub struct LinearAttentionQ4F32DecodeEncodeInputs<'tensor, 'rt> {
    pub input: &'tensor Tensor<'rt>,
    pub output: &'tensor Tensor<'rt>,
    pub weights: LinearAttentionQ4F32BlockWeights<'tensor, 'rt>,
    pub recurrent_state: &'tensor Tensor<'rt>,
    pub conv_history: &'tensor Tensor<'rt>,
    pub history_len: usize,
    pub dispatch: LinearAttentionQ4F32Dispatch,
    pub scratch: &'tensor LinearAttentionQ4F32DecodeScratch<'rt>,
}

/// Preallocated scratch tensors for repeated Qwen full-attention q4 block dispatches.
pub struct FullAttentionQ4F32Scratch<'rt> {
    attention_input: Tensor<'rt>,
    attention_input_f16: MetalBuffer<'rt>,
    qkv_concat: Tensor<'rt>,
    q_and_gate: Tensor<'rt>,
    k_raw_flat: Tensor<'rt>,
    v_flat: Tensor<'rt>,
    q_raw: Tensor<'rt>,
    q_gate: Tensor<'rt>,
    q_rope: Tensor<'rt>,
    k_rope: Tensor<'rt>,
    q_rope_f16: MetalBuffer<'rt>,
    k_rope_f16: MetalBuffer<'rt>,
    v_flat_f16: MetalBuffer<'rt>,
    context: Tensor<'rt>,
    gated_context: Tensor<'rt>,
    gated_context_f16: MetalBuffer<'rt>,
    attention_residual: Tensor<'rt>,
    mlp_input: Tensor<'rt>,
    mlp_input_f16: MetalBuffer<'rt>,
    mlp_gate_up: Tensor<'rt>,
    mlp_gate: Option<Tensor<'rt>>,
    mlp_up: Option<Tensor<'rt>>,
    mlp_activated: Tensor<'rt>,
    mlp_activated_f16: MetalBuffer<'rt>,
    block_output: Tensor<'rt>,
}

/// Preallocated scratch tensors for repeated Qwen linear-attention prefill.
pub struct LinearAttentionQ4F32PrefillScratch<'rt> {
    attention_input: Tensor<'rt>,
    attention_input_f16: Option<MetalBuffer<'rt>>,
    input_proj_concat: Option<Tensor<'rt>>,
    qkv: Tensor<'rt>,
    z: Tensor<'rt>,
    a: Tensor<'rt>,
    b: Tensor<'rt>,
    gate_decay: Tensor<'rt>,
    gate_beta: Tensor<'rt>,
    conv_out: Tensor<'rt>,
    q_raw: Tensor<'rt>,
    k_raw: Tensor<'rt>,
    v: Tensor<'rt>,
    q: Tensor<'rt>,
    k: Tensor<'rt>,
    y: Tensor<'rt>,
    normed: Tensor<'rt>,
    attention_residual: Tensor<'rt>,
    mlp_input: Tensor<'rt>,
    mlp_input_f16: Option<MetalBuffer<'rt>>,
    mlp_gate_up: Option<Tensor<'rt>>,
    mlp_gate: Tensor<'rt>,
    mlp_up: Option<Tensor<'rt>>,
    block_output: Tensor<'rt>,
}

/// Preallocated scratch tensors for single-token Qwen full-attention decode.
pub struct FullAttentionQ4F32DecodeScratch<'rt> {
    attention_input: Tensor<'rt>,
    q_and_gate: Tensor<'rt>,
    k_raw_flat: Tensor<'rt>,
    v_flat: Tensor<'rt>,
    q_raw: Tensor<'rt>,
    q_gate: Tensor<'rt>,
    q_rope: Tensor<'rt>,
    k_rope: Tensor<'rt>,
    context: Tensor<'rt>,
    gated_context: Tensor<'rt>,
    attention_residual: Tensor<'rt>,
    mlp_input: Tensor<'rt>,
    mlp_gate: Tensor<'rt>,
    mlp_up: Tensor<'rt>,
    mlp_activated: Tensor<'rt>,
    block_output: Tensor<'rt>,
}

/// Preallocated scratch tensors for single-token Qwen linear-attention decode.
pub struct LinearAttentionQ4F32DecodeScratch<'rt> {
    attention_input: Tensor<'rt>,
    qkv: Tensor<'rt>,
    z: Tensor<'rt>,
    a: Tensor<'rt>,
    b: Tensor<'rt>,
    conv_out: Tensor<'rt>,
    q_raw: Tensor<'rt>,
    k_raw: Tensor<'rt>,
    v: Tensor<'rt>,
    q: Tensor<'rt>,
    k: Tensor<'rt>,
    y: Tensor<'rt>,
    normed: Tensor<'rt>,
    gated_heads: Tensor<'rt>,
    attention_residual: Tensor<'rt>,
    mlp_input: Tensor<'rt>,
    mlp_gate: Tensor<'rt>,
    mlp_up: Tensor<'rt>,
    mlp_activated: Tensor<'rt>,
    block_output: Tensor<'rt>,
}

impl<'rt> FullAttentionQ4F32Scratch<'rt> {
    pub fn byte_len(&self) -> usize {
        self.attention_input.byte_len()
            + self.attention_input_f16.byte_len()
            + self.qkv_concat.byte_len()
            + self.q_and_gate.byte_len()
            + self.k_raw_flat.byte_len()
            + self.v_flat.byte_len()
            + self.q_raw.byte_len()
            + self.q_gate.byte_len()
            + self.q_rope.byte_len()
            + self.k_rope.byte_len()
            + self.q_rope_f16.byte_len()
            + self.k_rope_f16.byte_len()
            + self.v_flat_f16.byte_len()
            + self.context.byte_len()
            + self.gated_context.byte_len()
            + self.gated_context_f16.byte_len()
            + self.attention_residual.byte_len()
            + self.mlp_input.byte_len()
            + self.mlp_input_f16.byte_len()
            + self.mlp_gate_up.byte_len()
            + self.mlp_gate.as_ref().map_or(0, Tensor::byte_len)
            + self.mlp_up.as_ref().map_or(0, Tensor::byte_len)
            + self.mlp_activated.byte_len()
            + self.mlp_activated_f16.byte_len()
            + self.block_output.byte_len()
    }

    /// Output tensor from the attention/residual half.
    pub fn attention_residual(&self) -> &Tensor<'rt> {
        &self.attention_residual
    }

    /// RoPE-applied key tensor shaped `[seq_len * num_key_value_heads, head_dim]`.
    pub fn key(&self) -> &Tensor<'rt> {
        &self.k_rope
    }

    /// Value tensor shaped `[seq_len * num_key_value_heads, head_dim]`.
    pub fn value(&self) -> &Tensor<'rt> {
        &self.v_flat
    }

    /// Output tensor from the complete transformer block.
    pub fn block_output(&self) -> &Tensor<'rt> {
        &self.block_output
    }

    /// Sequence length represented by this scratch allocation.
    pub fn seq_len(&self) -> usize {
        self.block_output.shape().dims()[0]
    }
}

impl<'rt> LinearAttentionQ4F32PrefillScratch<'rt> {
    pub fn byte_len(&self) -> usize {
        self.attention_input.byte_len()
            + self
                .attention_input_f16
                .as_ref()
                .map_or(0, MetalBuffer::byte_len)
            + self.input_proj_concat.as_ref().map_or(0, Tensor::byte_len)
            + self.qkv.byte_len()
            + self.z.byte_len()
            + self.a.byte_len()
            + self.b.byte_len()
            + self.gate_decay.byte_len()
            + self.gate_beta.byte_len()
            + self.conv_out.byte_len()
            + self.q_raw.byte_len()
            + self.k_raw.byte_len()
            + self.v.byte_len()
            + self.q.byte_len()
            + self.k.byte_len()
            + self.y.byte_len()
            + self.normed.byte_len()
            + self.attention_residual.byte_len()
            + self.mlp_input.byte_len()
            + self.mlp_input_f16.as_ref().map_or(0, MetalBuffer::byte_len)
            + self.mlp_gate_up.as_ref().map_or(0, Tensor::byte_len)
            + self.mlp_gate.byte_len()
            + self.mlp_up.as_ref().map_or(0, Tensor::byte_len)
            + self.block_output.byte_len()
    }

    /// Output tensor from the complete transformer block.
    pub fn block_output(&self) -> &Tensor<'rt> {
        &self.block_output
    }

    /// Sequence length represented by this scratch allocation.
    pub fn seq_len(&self) -> usize {
        self.block_output.shape().dims()[0]
    }
}

impl<'rt> FullAttentionQ4F32DecodeScratch<'rt> {
    pub fn byte_len(&self) -> usize {
        self.attention_input.byte_len()
            + self.q_and_gate.byte_len()
            + self.k_raw_flat.byte_len()
            + self.v_flat.byte_len()
            + self.q_raw.byte_len()
            + self.q_gate.byte_len()
            + self.q_rope.byte_len()
            + self.k_rope.byte_len()
            + self.context.byte_len()
            + self.gated_context.byte_len()
            + self.attention_residual.byte_len()
            + self.mlp_input.byte_len()
            + self.mlp_gate.byte_len()
            + self.mlp_up.byte_len()
            + self.mlp_activated.byte_len()
            + self.block_output.byte_len()
    }

    /// Output tensor from the complete transformer block.
    pub fn block_output(&self) -> &Tensor<'rt> {
        &self.block_output
    }
}

impl<'rt> LinearAttentionQ4F32DecodeScratch<'rt> {
    pub fn byte_len(&self) -> usize {
        self.attention_input.byte_len()
            + self.qkv.byte_len()
            + self.z.byte_len()
            + self.a.byte_len()
            + self.b.byte_len()
            + self.conv_out.byte_len()
            + self.q_raw.byte_len()
            + self.k_raw.byte_len()
            + self.v.byte_len()
            + self.q.byte_len()
            + self.k.byte_len()
            + self.y.byte_len()
            + self.normed.byte_len()
            + self.gated_heads.byte_len()
            + self.attention_residual.byte_len()
            + self.mlp_input.byte_len()
            + self.mlp_gate.byte_len()
            + self.mlp_up.byte_len()
            + self.mlp_activated.byte_len()
            + self.block_output.byte_len()
    }

    /// Output tensor from the complete transformer block.
    pub fn block_output(&self) -> &Tensor<'rt> {
        &self.block_output
    }
}

impl MetalRuntime {
    /// Create a Metal runtime and compile the smoke kernel library.
    pub fn new() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        call_native(|err| unsafe {
            sys::is_metal_runtime_create(
                SMOKE_SOURCE.as_ptr().cast(),
                SMOKE_SOURCE.len(),
                &mut raw,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;

        let raw = NonNull::new(raw).ok_or_else(|| {
            RuntimeError::new("native Metal runtime creation returned a null handle")
        })?;
        Ok(Self { raw })
    }

    /// Allocate a Metal buffer with the given logical byte length.
    pub fn alloc_buffer(&self, byte_len: usize) -> Result<MetalBuffer<'_>> {
        MetalBuffer::alloc(self, byte_len)
    }

    /// Allocate a Metal buffer initialized from an `f32` slice.
    pub fn buffer_from_f32_slice(&self, values: &[f32]) -> Result<MetalBuffer<'_>> {
        MetalBuffer::from_f32_slice(self, values)
    }

    /// Allocate a Metal buffer initialized from a `u32` slice.
    pub fn buffer_from_u32_slice(&self, values: &[u32]) -> Result<MetalBuffer<'_>> {
        MetalBuffer::from_u32_slice(self, values)
    }

    /// Allocate a device-resident f32 KV cache.
    pub fn alloc_f32_kv_cache(
        &self,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<MetalF32KvCache<'_>> {
        MetalF32KvCache::new(self, max_seq_len, num_kv_heads, head_dim)
    }

    /// Begin a command batch for encoding one or more dispatches.
    pub fn begin_commands(&self) -> Result<CommandBatch<'_>> {
        CommandBatch::begin(self)
    }

    /// Allocate a Metal-backed f32 tensor initialized from host values.
    pub fn tensor_from_f32_slice(
        &self,
        shape: impl Into<Shape>,
        values: &[f32],
    ) -> Result<Tensor<'_>> {
        Tensor::from_f32_slice(self, shape, values)
    }

    /// Allocate a zero-initialized Metal-backed f32 tensor.
    pub fn zeros_f32(&self, shape: impl Into<Shape>) -> Result<Tensor<'_>> {
        Tensor::zeros_f32(self, shape)
    }

    /// Allocate a Metal-backed f32 tensor without initializing its contents.
    pub fn empty_f32(&self, shape: impl Into<Shape>) -> Result<Tensor<'_>> {
        Tensor::empty_f32(self, shape)
    }

    /// Upload a q4 affine matrix to Metal buffers.
    pub fn upload_q4_affine(&self, weight: &Q4AffineMatrix) -> Result<MetalQ4AffineMatrix<'_>> {
        MetalQ4AffineMatrix::upload(self, weight)
    }

    /// Upload a q4 affine matrix without the optional dequantized f16 cache.
    pub fn upload_q4_affine_q4_only(
        &self,
        weight: &Q4AffineMatrix,
    ) -> Result<MetalQ4AffineMatrix<'_>> {
        MetalQ4AffineMatrix::upload_q4_only(self, weight)
    }

    /// Upload a q4 affine matrix as a dequantized f16 cache only.
    pub fn upload_q4_affine_f16_only(
        &self,
        weight: &Q4AffineMatrix,
    ) -> Result<MetalQ4AffineMatrix<'_>> {
        MetalQ4AffineMatrix::upload_f16_only(self, weight)
    }

    /// Upload multiple q4 affine matrices as one concatenated dequantized f16 matrix.
    pub fn upload_q4_f16_concat(
        &self,
        weights: &[&Q4AffineMatrix],
    ) -> Result<MetalQ4F16ConcatMatrix<'_>> {
        MetalQ4F16ConcatMatrix::upload(self, weights)
    }

    /// Dispatch the `scale_f32` smoke kernel and return the readback output.
    pub fn scale_f32(&self, input: &[f32], scale: f32) -> Result<Vec<f32>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }

        let input_buffer = self.buffer_from_f32_slice(input)?;
        let output_buffer = self.alloc_buffer(std::mem::size_of_val(input))?;
        let mut commands = self.begin_commands()?;
        commands.encode_scale_f32(&input_buffer, &output_buffer, input.len(), scale)?;
        commands.commit_and_wait()?;
        output_buffer.read_f32(input.len())
    }

    /// Apply f32 RMSNorm over the last dimension of `input`.
    pub fn rms_norm_f32<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weight: &Tensor<'rt>,
        epsilon: f32,
    ) -> Result<Tensor<'rt>> {
        let (rows, hidden) = validate_rms_norm_f32_input(input, weight)?;
        let output = Tensor::empty_f32(self, input.shape().clone())?;
        let mut commands = self.begin_commands()?;
        commands.encode_rms_norm_f32(
            input.metal_buffer(),
            weight.metal_buffer(),
            output.metal_buffer(),
            rows,
            hidden,
            epsilon,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Encode f32 RMSNorm into an existing command batch.
    pub fn encode_rms_norm_f32_tensor<'rt>(
        &'rt self,
        commands: &mut CommandBatch<'rt>,
        input: &Tensor<'rt>,
        weight: &Tensor<'rt>,
        output: &Tensor<'rt>,
        epsilon: f32,
    ) -> Result<()> {
        let (rows, hidden) = validate_rms_norm_f32_input(input, weight)?;
        ensure_f32(output, "rms_norm output")?;
        if output.shape().dims() != [rows, hidden] {
            return Err(RuntimeError::new(format!(
                "rms_norm output shape {:?} does not match expected [{rows}, {hidden}]",
                output.shape().dims()
            ))
            .into());
        }
        commands.encode_rms_norm_f32(
            input.metal_buffer(),
            weight.metal_buffer(),
            output.metal_buffer(),
            rows,
            hidden,
            epsilon,
        )?;
        Ok(())
    }

    /// Apply multiple f32 RMSNorm dispatches in one command batch.
    pub fn rms_norm_f32_batch<'rt>(
        &'rt self,
        inputs: &[RmsNormF32Input<'_, 'rt>],
    ) -> Result<Vec<Tensor<'rt>>> {
        if inputs.is_empty() {
            return Err(RuntimeError::new("rms_norm_f32_batch inputs must not be empty").into());
        }
        let mut outputs = Vec::with_capacity(inputs.len());
        let mut dispatches = Vec::with_capacity(inputs.len());
        for input in inputs {
            let dispatch = validate_rms_norm_f32_input(input.input, input.weight)?;
            outputs.push(Tensor::empty_f32(self, input.input.shape().clone())?);
            dispatches.push(dispatch);
        }

        let mut commands = self.begin_commands()?;
        for ((input, output), (rows, hidden)) in
            inputs.iter().zip(outputs.iter()).zip(dispatches.iter())
        {
            commands.encode_rms_norm_f32(
                input.input.metal_buffer(),
                input.weight.metal_buffer(),
                output.metal_buffer(),
                *rows,
                *hidden,
                input.epsilon,
            )?;
        }
        commands.commit_and_wait()?;
        Ok(outputs)
    }

    /// Apply an f32 dense linear projection.
    ///
    /// `input` shape is `[batch, in_features]`, `weight` shape is
    /// `[out_features, in_features]`, and optional `bias` shape is
    /// `[out_features]`.
    pub fn linear_f32<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weight: &Tensor<'rt>,
        bias: Option<&Tensor<'rt>>,
    ) -> Result<Tensor<'rt>> {
        ensure_f32(input, "linear input")?;
        ensure_f32(weight, "linear weight")?;
        let input_dims = input.shape().dims();
        let weight_dims = weight.shape().dims();
        if input_dims.len() != 2 {
            return Err(RuntimeError::new(format!(
                "linear input must have rank 2, got shape {input_dims:?}"
            ))
            .into());
        }
        if weight_dims.len() != 2 {
            return Err(RuntimeError::new(format!(
                "linear weight must have rank 2, got shape {weight_dims:?}"
            ))
            .into());
        }

        let batch_size = input_dims[0];
        let in_features = input_dims[1];
        let out_features = weight_dims[0];
        let weight_in_features = weight_dims[1];
        if in_features != weight_in_features {
            return Err(RuntimeError::new(format!(
                "linear input features {in_features} do not match weight input features {weight_in_features}"
            ))
            .into());
        }
        if let Some(bias) = bias {
            ensure_f32(bias, "linear bias")?;
            if bias.shape().dims() != [out_features] {
                return Err(RuntimeError::new(format!(
                    "linear bias shape {:?} does not match out_features {out_features}",
                    bias.shape().dims()
                ))
                .into());
            }
        }

        let output = Tensor::empty_f32(self, [batch_size, out_features])?;
        let mut commands = self.begin_commands()?;
        commands.encode_linear_f32(
            input.metal_buffer(),
            weight.metal_buffer(),
            bias.map(Tensor::metal_buffer),
            output.metal_buffer(),
            LinearF32Dispatch {
                batch_size,
                in_features,
                out_features,
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply elementwise `silu(gate) * up`.
    pub fn silu_mul_f32<'rt>(
        &'rt self,
        gate: &Tensor<'rt>,
        up: &Tensor<'rt>,
    ) -> Result<Tensor<'rt>> {
        validate_same_f32_shape(gate, up, "silu_mul")?;
        let output = Tensor::empty_f32(self, gate.shape().clone())?;
        let mut commands = self.begin_commands()?;
        commands.encode_silu_mul_f32(
            gate.metal_buffer(),
            up.metal_buffer(),
            output.metal_buffer(),
            gate.element_count(),
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply elementwise `sigmoid(gate) * value`.
    pub fn sigmoid_mul_f32<'rt>(
        &'rt self,
        gate: &Tensor<'rt>,
        value: &Tensor<'rt>,
    ) -> Result<Tensor<'rt>> {
        validate_same_f32_shape(gate, value, "sigmoid_mul")?;
        let output = Tensor::empty_f32(self, gate.shape().clone())?;
        let mut commands = self.begin_commands()?;
        commands.encode_sigmoid_mul_f32(
            gate.metal_buffer(),
            value.metal_buffer(),
            output.metal_buffer(),
            gate.element_count(),
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply depthwise causal conv1d followed by SiLU activation.
    ///
    /// `input` shape is `[seq_len, channels]`, and `weight` shape is
    /// `[channels, kernel_dim, 1]`.
    pub fn depthwise_causal_conv1d_silu_f32<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weight: &Tensor<'rt>,
    ) -> Result<Tensor<'rt>> {
        ensure_f32(input, "depthwise_causal_conv1d_silu input")?;
        ensure_f32(weight, "depthwise_causal_conv1d_silu weight")?;
        let input_dims = input.shape().dims();
        let weight_dims = weight.shape().dims();
        if input_dims.len() != 2 {
            return Err(RuntimeError::new(format!(
                "depthwise_causal_conv1d_silu input must have rank 2, got shape {input_dims:?}"
            ))
            .into());
        }
        if weight_dims.len() != 3 {
            return Err(RuntimeError::new(format!(
                "depthwise_causal_conv1d_silu weight must have rank 3, got shape {weight_dims:?}"
            ))
            .into());
        }

        let seq_len = input_dims[0];
        let channels = input_dims[1];
        let weight_channels = weight_dims[0];
        let kernel_dim = weight_dims[1];
        let weight_inner = weight_dims[2];
        if seq_len == 0 || channels == 0 || kernel_dim == 0 {
            return Err(RuntimeError::new(
                "depthwise_causal_conv1d_silu seq_len, channels, and kernel_dim must be > 0",
            )
            .into());
        }
        if weight_channels != channels || weight_inner != 1 {
            return Err(RuntimeError::new(format!(
                "depthwise_causal_conv1d_silu weight shape {weight_dims:?} does not match input channels {channels}"
            ))
            .into());
        }

        let output = Tensor::empty_f32(self, input.shape().clone())?;
        let mut commands = self.begin_commands()?;
        commands.encode_depthwise_causal_conv1d_silu_f32(
            input.metal_buffer(),
            weight.metal_buffer(),
            output.metal_buffer(),
            DepthwiseConv1dF32Dispatch {
                seq_len,
                channels,
                kernel_dim,
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply one linear-attention decode conv step and update the rolling history.
    pub fn linear_attention_decode_conv1d_silu_f32<'rt>(
        &'rt self,
        current: &Tensor<'rt>,
        history: &Tensor<'rt>,
        weight: &Tensor<'rt>,
        history_len: usize,
    ) -> Result<Tensor<'rt>> {
        let (channels, kernel_dim) =
            validate_decode_conv1d_inputs(current, history, weight, history_len)?;
        let output = Tensor::empty_f32(self, [1, channels])?;
        let mut commands = self.begin_commands()?;
        commands.encode_linear_attention_decode_conv1d_silu_f32(
            current.metal_buffer(),
            history.metal_buffer(),
            weight.metal_buffer(),
            output.metal_buffer(),
            LinearAttentionDecodeConv1dF32Dispatch {
                channels,
                kernel_dim,
                history_len,
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply elementwise f32 addition.
    pub fn add_f32<'rt>(&'rt self, left: &Tensor<'rt>, right: &Tensor<'rt>) -> Result<Tensor<'rt>> {
        validate_same_f32_shape(left, right, "add_f32")?;
        let output = Tensor::empty_f32(self, left.shape().clone())?;
        let mut commands = self.begin_commands()?;
        commands.encode_add_f32(
            left.metal_buffer(),
            right.metal_buffer(),
            output.metal_buffer(),
            left.element_count(),
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Split q_proj output laid out as per-head `[q, gate]` blocks.
    ///
    /// Input shape is `[batch_size, num_heads * 2 * head_dim]`. Returned
    /// tensors are both shaped `[batch_size * num_heads, head_dim]`.
    pub fn split_q_gate_f32<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(Tensor<'rt>, Tensor<'rt>)> {
        ensure_f32(input, "split_q_gate input")?;
        let input_dims = input.shape().dims();
        if input_dims.len() != 2 {
            return Err(RuntimeError::new(format!(
                "split_q_gate input must have rank 2, got shape {input_dims:?}"
            ))
            .into());
        }
        if num_heads == 0 || head_dim == 0 {
            return Err(
                RuntimeError::new("split_q_gate num_heads and head_dim must be > 0").into(),
            );
        }
        let expected_features = num_heads
            .checked_mul(2)
            .and_then(|value| value.checked_mul(head_dim))
            .ok_or_else(|| RuntimeError::new("split_q_gate feature count overflow"))?;
        if input_dims[1] != expected_features {
            return Err(RuntimeError::new(format!(
                "split_q_gate input features {} do not match expected {expected_features}",
                input_dims[1]
            ))
            .into());
        }
        let batch_heads = input_dims[0]
            .checked_mul(num_heads)
            .ok_or_else(|| RuntimeError::new("split_q_gate output row count overflow"))?;
        let q = Tensor::empty_f32(self, [batch_heads, head_dim])?;
        let gate = Tensor::empty_f32(self, [batch_heads, head_dim])?;
        let mut commands = self.begin_commands()?;
        commands.encode_split_q_gate_f32(
            input.metal_buffer(),
            q.metal_buffer(),
            gate.metal_buffer(),
            SplitQGateF32Dispatch {
                batch_size: input_dims[0],
                num_heads,
                head_dim,
            },
        )?;
        commands.commit_and_wait()?;
        Ok((q, gate))
    }

    /// Split Qwen linear-attention q/k/v blocks.
    ///
    /// Input shape is `[seq_len, 2 * num_key_heads * key_head_dim
    /// + num_value_heads * value_head_dim]`. Returned tensors are shaped
    /// `[seq_len * num_key_heads, key_head_dim]`,
    /// `[seq_len * num_key_heads, key_head_dim]`, and
    /// `[seq_len * num_value_heads, value_head_dim]`.
    pub fn split_qkv_f32<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
    ) -> Result<(Tensor<'rt>, Tensor<'rt>, Tensor<'rt>)> {
        ensure_f32(input, "split_qkv input")?;
        let input_dims = input.shape().dims();
        if input_dims.len() != 2 {
            return Err(RuntimeError::new(format!(
                "split_qkv input must have rank 2, got shape {input_dims:?}"
            ))
            .into());
        }
        let seq_len = input_dims[0];
        validate_split_qkv_dims(
            input_dims[1],
            seq_len,
            num_key_heads,
            num_value_heads,
            key_head_dim,
            value_head_dim,
            "split_qkv",
        )?;
        let key_rows = seq_len
            .checked_mul(num_key_heads)
            .ok_or_else(|| RuntimeError::new("split_qkv key row count overflow"))?;
        let value_rows = seq_len
            .checked_mul(num_value_heads)
            .ok_or_else(|| RuntimeError::new("split_qkv value row count overflow"))?;
        let q = Tensor::empty_f32(self, [key_rows, key_head_dim])?;
        let k = Tensor::empty_f32(self, [key_rows, key_head_dim])?;
        let v = Tensor::empty_f32(self, [value_rows, value_head_dim])?;
        let mut commands = self.begin_commands()?;
        commands.encode_split_qkv_f32(
            input.metal_buffer(),
            q.metal_buffer(),
            k.metal_buffer(),
            v.metal_buffer(),
            SplitQkvF32Dispatch {
                seq_len,
                num_key_heads,
                num_value_heads,
                key_head_dim,
                value_head_dim,
            },
        )?;
        commands.commit_and_wait()?;
        Ok((q, k, v))
    }

    /// Apply Qwen linear-attention gated delta recurrence.
    pub fn gated_delta_f32<'rt>(
        &'rt self,
        inputs: GatedDeltaF32Inputs<'_, 'rt>,
        dispatch: GatedDeltaF32Dispatch,
    ) -> Result<Tensor<'rt>> {
        validate_gated_delta_inputs(inputs, dispatch)?;
        let output = Tensor::empty_f32(
            self,
            [
                dispatch.seq_len * dispatch.num_value_heads,
                dispatch.value_head_dim,
            ],
        )?;
        let mut commands = self.begin_commands()?;
        commands.encode_gated_delta_f32(
            GatedDeltaF32Buffers {
                q: inputs.q.metal_buffer(),
                k: inputs.k.metal_buffer(),
                v: inputs.v.metal_buffer(),
                a: inputs.a.metal_buffer(),
                b: inputs.b.metal_buffer(),
                a_log: inputs.a_log.metal_buffer(),
                dt_bias: inputs.dt_bias.metal_buffer(),
                output: output.metal_buffer(),
            },
            dispatch,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply gated delta recurrence and write the final recurrent state.
    pub fn gated_delta_f32_with_state<'rt>(
        &'rt self,
        inputs: GatedDeltaWithStateF32Inputs<'_, 'rt>,
        dispatch: GatedDeltaF32Dispatch,
    ) -> Result<Tensor<'rt>> {
        validate_gated_delta_with_state_inputs(inputs, dispatch)?;
        let output = Tensor::empty_f32(
            self,
            [
                dispatch.seq_len * dispatch.num_value_heads,
                dispatch.value_head_dim,
            ],
        )?;
        let mut commands = self.begin_commands()?;
        commands.encode_gated_delta_with_state_f32(
            GatedDeltaWithStateF32Buffers {
                q: inputs.q.metal_buffer(),
                k: inputs.k.metal_buffer(),
                v: inputs.v.metal_buffer(),
                a: inputs.a.metal_buffer(),
                b: inputs.b.metal_buffer(),
                a_log: inputs.a_log.metal_buffer(),
                dt_bias: inputs.dt_bias.metal_buffer(),
                state: inputs.state.metal_buffer(),
                output: output.metal_buffer(),
            },
            dispatch,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply one Qwen linear-attention gated delta decode step and update state.
    pub fn gated_delta_step_f32<'rt>(
        &'rt self,
        inputs: GatedDeltaStepF32Inputs<'_, 'rt>,
        dispatch: GatedDeltaStepF32Dispatch,
    ) -> Result<Tensor<'rt>> {
        validate_gated_delta_step_inputs(inputs, dispatch)?;
        let output = Tensor::empty_f32(self, [dispatch.num_value_heads, dispatch.value_head_dim])?;
        let mut commands = self.begin_commands()?;
        commands.encode_gated_delta_step_f32(
            GatedDeltaStepF32Buffers {
                q: inputs.q.metal_buffer(),
                k: inputs.k.metal_buffer(),
                v: inputs.v.metal_buffer(),
                a: inputs.a.metal_buffer(),
                b: inputs.b.metal_buffer(),
                a_log: inputs.a_log.metal_buffer(),
                dt_bias: inputs.dt_bias.metal_buffer(),
                state: inputs.state.metal_buffer(),
                output: output.metal_buffer(),
            },
            dispatch,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply MLX-compatible non-traditional RoPE over the first `rotary_dim` features.
    ///
    /// Input and output shapes are `[seq_len * num_heads, head_dim]`.
    pub fn rope_f32<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: f32,
    ) -> Result<Tensor<'rt>> {
        self.rope_f32_with_position_offset(
            input,
            RopeF32Dispatch {
                seq_len,
                num_heads,
                head_dim,
                rotary_dim,
                theta,
            },
            0,
        )
    }

    /// Apply MLX-compatible non-traditional RoPE with an absolute position offset.
    pub fn rope_f32_with_position_offset<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        dispatch: RopeF32Dispatch,
        position_offset: usize,
    ) -> Result<Tensor<'rt>> {
        validate_rope_inputs(
            input,
            dispatch.seq_len,
            dispatch.num_heads,
            dispatch.head_dim,
            dispatch.rotary_dim,
            dispatch.theta,
        )?;
        let output = Tensor::empty_f32(self, input.shape().clone())?;
        let mut commands = self.begin_commands()?;
        commands.encode_rope_f32(
            input.metal_buffer(),
            output.metal_buffer(),
            dispatch,
            position_offset,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply fused Q/K RMSNorm followed by MLX-compatible non-traditional RoPE.
    ///
    /// `q_input` is shaped `[seq_len * num_attention_heads, head_dim]`, and
    /// `k_input` is shaped `[seq_len * num_key_value_heads, head_dim]`.
    pub fn qk_rms_norm_rope_f32<'rt>(
        &'rt self,
        q_input: &Tensor<'rt>,
        k_input: &Tensor<'rt>,
        q_weight: &Tensor<'rt>,
        k_weight: &Tensor<'rt>,
        dispatch: QkRmsNormRopeF32Dispatch,
    ) -> Result<(Tensor<'rt>, Tensor<'rt>)> {
        validate_qk_rms_norm_rope_inputs(q_input, k_input, q_weight, k_weight, dispatch)?;
        let q_output = Tensor::empty_f32(self, q_input.shape().clone())?;
        let k_output = Tensor::empty_f32(self, k_input.shape().clone())?;
        let mut commands = self.begin_commands()?;
        commands.encode_qk_rms_norm_rope_f32(
            QkRmsNormRopeF32Buffers {
                q_input: q_input.metal_buffer(),
                k_input: k_input.metal_buffer(),
                q_weight: q_weight.metal_buffer(),
                k_weight: k_weight.metal_buffer(),
                q_output: q_output.metal_buffer(),
                k_output: k_output.metal_buffer(),
            },
            dispatch,
            0,
        )?;
        commands.commit_and_wait()?;
        Ok((q_output, k_output))
    }

    /// Apply fused Q/K RMSNorm followed by RoPE, writing f32 outputs and
    /// internal f16 mirrors in the same native dispatch.
    pub fn qk_rms_norm_rope_f32_f16<'rt>(
        &'rt self,
        q_input: &Tensor<'rt>,
        k_input: &Tensor<'rt>,
        q_weight: &Tensor<'rt>,
        k_weight: &Tensor<'rt>,
        dispatch: QkRmsNormRopeF32Dispatch,
    ) -> Result<(Tensor<'rt>, Tensor<'rt>)> {
        validate_qk_rms_norm_rope_inputs(q_input, k_input, q_weight, k_weight, dispatch)?;
        let q_output = Tensor::empty_f32(self, q_input.shape().clone())?;
        let k_output = Tensor::empty_f32(self, k_input.shape().clone())?;
        let q_output_f16 = self.alloc_buffer(f16_byte_len(
            q_input.element_count(),
            "qk_rms_norm_rope q f16",
        )?)?;
        let k_output_f16 = self.alloc_buffer(f16_byte_len(
            k_input.element_count(),
            "qk_rms_norm_rope k f16",
        )?)?;
        let mut commands = self.begin_commands()?;
        commands.encode_qk_rms_norm_rope_f32_f16(
            QkRmsNormRopeF32F16Buffers {
                q_input: q_input.metal_buffer(),
                k_input: k_input.metal_buffer(),
                q_weight: q_weight.metal_buffer(),
                k_weight: k_weight.metal_buffer(),
                q_output: q_output.metal_buffer(),
                k_output: k_output.metal_buffer(),
                q_output_f16: &q_output_f16,
                k_output_f16: &k_output_f16,
            },
            dispatch,
            0,
            false,
        )?;
        commands.commit_and_wait()?;
        Ok((q_output, k_output))
    }

    /// Apply correctness-first causal scaled dot-product attention.
    ///
    /// `q` and output are shaped `[seq_len * num_heads, head_dim]`; `k` and `v`
    /// are shaped `[seq_len * num_kv_heads, head_dim]`.
    pub fn causal_attention_f32<'rt>(
        &'rt self,
        q: &Tensor<'rt>,
        k: &Tensor<'rt>,
        v: &Tensor<'rt>,
        dispatch: CausalAttentionF32Dispatch,
    ) -> Result<Tensor<'rt>> {
        validate_causal_attention_inputs(q, k, v, dispatch)?;
        let output = Tensor::empty_f32(self, q.shape().clone())?;
        let mut commands = self.begin_commands()?;
        commands.encode_causal_attention_f32(
            q.metal_buffer(),
            k.metal_buffer(),
            v.metal_buffer(),
            output.metal_buffer(),
            dispatch,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply f16-input causal scaled dot-product attention after converting
    /// f32 Q/K/V tensors to f16 device buffers.
    ///
    /// `q` and output are shaped `[seq_len * num_heads, head_dim]`; `k` and `v`
    /// are shaped `[seq_len * num_kv_heads, head_dim]`.
    pub fn causal_attention_f16_from_f32<'rt>(
        &'rt self,
        q: &Tensor<'rt>,
        k: &Tensor<'rt>,
        v: &Tensor<'rt>,
        dispatch: CausalAttentionF32Dispatch,
    ) -> Result<Tensor<'rt>> {
        validate_causal_attention_inputs(q, k, v, dispatch)?;
        let output = Tensor::empty_f32(self, q.shape().clone())?;
        let q_f16 =
            self.alloc_buffer(f16_byte_len(q.element_count(), "causal_attention f16 q")?)?;
        let k_f16 =
            self.alloc_buffer(f16_byte_len(k.element_count(), "causal_attention f16 k")?)?;
        let v_f16 =
            self.alloc_buffer(f16_byte_len(v.element_count(), "causal_attention f16 v")?)?;
        let mut commands = self.begin_commands()?;
        commands.encode_f32_to_f16(q.metal_buffer(), &q_f16, q.element_count())?;
        commands.encode_f32_to_f16(k.metal_buffer(), &k_f16, k.element_count())?;
        commands.encode_f32_to_f16(v.metal_buffer(), &v_f16, v.element_count())?;
        commands.encode_causal_attention_f16_f32(
            &q_f16,
            &k_f16,
            &v_f16,
            output.metal_buffer(),
            dispatch,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply native f16-input GQA causal scaled dot-product attention after
    /// converting f32 Q/K/V tensors to f16 device buffers.
    ///
    /// This explicit path is intended for correctness and performance
    /// evaluation against the MPSGraph f16 attention path.
    pub fn causal_attention_f16_native_from_f32<'rt>(
        &'rt self,
        q: &Tensor<'rt>,
        k: &Tensor<'rt>,
        v: &Tensor<'rt>,
        dispatch: CausalAttentionF32Dispatch,
    ) -> Result<Tensor<'rt>> {
        validate_causal_attention_inputs(q, k, v, dispatch)?;
        let output = Tensor::empty_f32(self, q.shape().clone())?;
        let q_f16 = self.alloc_buffer(f16_byte_len(
            q.element_count(),
            "causal_attention native f16 q",
        )?)?;
        let k_f16 = self.alloc_buffer(f16_byte_len(
            k.element_count(),
            "causal_attention native f16 k",
        )?)?;
        let v_f16 = self.alloc_buffer(f16_byte_len(
            v.element_count(),
            "causal_attention native f16 v",
        )?)?;
        let mut commands = self.begin_commands()?;
        commands.encode_f32_to_f16(q.metal_buffer(), &q_f16, q.element_count())?;
        commands.encode_f32_to_f16(k.metal_buffer(), &k_f16, k.element_count())?;
        commands.encode_f32_to_f16(v.metal_buffer(), &v_f16, v.element_count())?;
        commands.encode_causal_attention_f16_native_f32(
            &q_f16,
            &k_f16,
            &v_f16,
            output.metal_buffer(),
            dispatch,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply tiled-MMA f16-input GQA causal attention after converting f32
    /// Q/K/V tensors to f16 device buffers.
    pub fn causal_attention_f16_flash_from_f32<'rt>(
        &'rt self,
        q: &Tensor<'rt>,
        k: &Tensor<'rt>,
        v: &Tensor<'rt>,
        dispatch: CausalAttentionF32Dispatch,
    ) -> Result<Tensor<'rt>> {
        validate_causal_attention_inputs(q, k, v, dispatch)?;
        if dispatch.head_dim != FLASH_CAUSAL_ATTENTION_HEAD_DIM {
            return Err(RuntimeError::new(format!(
                "causal_attention flash requires head_dim {FLASH_CAUSAL_ATTENTION_HEAD_DIM}, got {}",
                dispatch.head_dim
            ))
            .into());
        }
        if dispatch.num_heads != dispatch.num_kv_heads * FLASH_CAUSAL_ATTENTION_GQA_FACTOR {
            return Err(RuntimeError::new(format!(
                "causal_attention flash requires GQA factor {FLASH_CAUSAL_ATTENTION_GQA_FACTOR}, got {} query heads and {} KV heads",
                dispatch.num_heads, dispatch.num_kv_heads
            ))
            .into());
        }
        let output = Tensor::empty_f32(self, q.shape().clone())?;
        let q_f16 = self.alloc_buffer(f16_byte_len(
            q.element_count(),
            "causal_attention flash f16 q",
        )?)?;
        let k_f16 = self.alloc_buffer(f16_byte_len(
            k.element_count(),
            "causal_attention flash f16 k",
        )?)?;
        let v_f16 = self.alloc_buffer(f16_byte_len(
            v.element_count(),
            "causal_attention flash f16 v",
        )?)?;
        let mut commands = self.begin_commands()?;
        commands.encode_f32_to_f16_head_major(
            q.metal_buffer(),
            &q_f16,
            dispatch.seq_len,
            dispatch.num_heads,
            dispatch.head_dim,
        )?;
        commands.encode_f32_to_f16_head_major(
            k.metal_buffer(),
            &k_f16,
            dispatch.seq_len,
            dispatch.num_kv_heads,
            dispatch.head_dim,
        )?;
        commands.encode_f32_to_f16_head_major(
            v.metal_buffer(),
            &v_f16,
            dispatch.seq_len,
            dispatch.num_kv_heads,
            dispatch.head_dim,
        )?;
        commands.encode_causal_attention_f16_flash_f32(
            &q_f16,
            &k_f16,
            &v_f16,
            output.metal_buffer(),
            dispatch,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Apply correctness-first single-token decode attention over cached KV.
    ///
    /// `q` and output are shaped `[num_heads, head_dim]`; `k` and `v` are
    /// shaped `[kv_len * num_kv_heads, head_dim]`.
    pub fn decode_attention_f32<'rt>(
        &'rt self,
        q: &Tensor<'rt>,
        k: &Tensor<'rt>,
        v: &Tensor<'rt>,
        dispatch: DecodeAttentionF32Dispatch,
    ) -> Result<Tensor<'rt>> {
        validate_decode_attention_inputs(q, k, v, dispatch)?;
        let output = Tensor::empty_f32(self, q.shape().clone())?;
        let mut commands = self.begin_commands()?;
        commands.encode_decode_attention_f32(
            q.metal_buffer(),
            k.metal_buffer(),
            v.metal_buffer(),
            output.metal_buffer(),
            dispatch,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Append one or more token KV rows into a device-resident f32 KV cache.
    ///
    /// `k` and `v` must both be shaped `[token_count * num_kv_heads, head_dim]`.
    pub fn append_f32_kv_cache<'rt>(
        &'rt self,
        cache: &mut MetalF32KvCache<'rt>,
        k: &Tensor<'rt>,
        v: &Tensor<'rt>,
    ) -> Result<()> {
        let token_count = validate_kv_cache_append_inputs(cache, k, v)?;
        let element_count = token_count
            .checked_mul(cache.values_per_token())
            .ok_or_else(|| RuntimeError::new("KV cache append element count overflow"))?;
        let dst_element_offset = cache.append_destination_element_offset(token_count)?;
        let mut commands = self.begin_commands()?;
        commands.encode_copy_f32(
            k.metal_buffer(),
            cache.k_buffer(),
            0,
            dst_element_offset,
            element_count,
        )?;
        commands.encode_copy_f32(
            v.metal_buffer(),
            cache.v_buffer(),
            0,
            dst_element_offset,
            element_count,
        )?;
        commands.commit_and_wait()?;
        cache.mark_appended(token_count);
        Ok(())
    }

    /// Copy f32 elements between device-resident tensors.
    pub fn copy_f32<'rt>(
        &'rt self,
        source: &Tensor<'rt>,
        destination: &Tensor<'rt>,
        source_element_offset: usize,
        destination_element_offset: usize,
        count: usize,
    ) -> Result<()> {
        ensure_f32(source, "copy_f32 source")?;
        ensure_f32(destination, "copy_f32 destination")?;
        validate_tensor_copy_range(source, source_element_offset, count, "copy_f32 source")?;
        validate_tensor_copy_range(
            destination,
            destination_element_offset,
            count,
            "copy_f32 destination",
        )?;
        let mut commands = self.begin_commands()?;
        commands.encode_copy_f32(
            source.metal_buffer(),
            destination.metal_buffer(),
            source_element_offset,
            destination_element_offset,
            count,
        )?;
        commands.commit_and_wait()
    }

    /// Apply single-token decode attention over a device-resident f32 KV cache.
    pub fn decode_attention_f32_cached<'rt>(
        &'rt self,
        q: &Tensor<'rt>,
        cache: &MetalF32KvCache<'rt>,
        num_heads: usize,
    ) -> Result<Tensor<'rt>> {
        validate_cached_decode_attention_inputs(q, cache, num_heads)?;
        let output = Tensor::empty_f32(self, q.shape().clone())?;
        let mut commands = self.begin_commands()?;
        commands.encode_decode_attention_f32(
            q.metal_buffer(),
            cache.k_buffer(),
            cache.v_buffer(),
            output.metal_buffer(),
            DecodeAttentionF32Dispatch {
                kv_len: cache.seq_len(),
                num_heads,
                num_kv_heads: cache.num_kv_heads(),
                head_dim: cache.head_dim(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Reference q4 linear path: dequantize q4 weights to f32, then dispatch `linear_f32`.
    pub fn linear_q4_reference<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weight: &Q4AffineMatrix,
        bias: Option<&Tensor<'rt>>,
    ) -> Result<Tensor<'rt>> {
        ensure_f32(input, "linear_q4 input")?;
        let input_dims = input.shape().dims();
        if input_dims.len() != 2 {
            return Err(RuntimeError::new(format!(
                "linear_q4 input must have rank 2, got shape {input_dims:?}"
            ))
            .into());
        }
        let in_features = input_dims[1];
        if in_features != weight.in_features() {
            return Err(RuntimeError::new(format!(
                "linear_q4 input features {in_features} do not match q4 weight input features {}",
                weight.in_features()
            ))
            .into());
        }
        if let Some(bias) = bias {
            ensure_f32(bias, "linear_q4 bias")?;
            if bias.shape().dims() != [weight.out_features()] {
                return Err(RuntimeError::new(format!(
                    "linear_q4 bias shape {:?} does not match out_features {}",
                    bias.shape().dims(),
                    weight.out_features()
                ))
                .into());
            }
        }

        let dequantized = weight.dequantize_f32()?;
        let dense_weight = self
            .tensor_from_f32_slice([weight.out_features(), weight.in_features()], &dequantized)?;
        self.linear_f32(input, &dense_weight, bias)
    }

    /// Fused q4 linear path: dequantize q4 weights inside the Metal kernel.
    pub fn linear_q4_fused<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        bias: Option<&Tensor<'rt>>,
    ) -> Result<Tensor<'rt>> {
        let (batch_size, in_features) = validate_linear_q4_input(input, weight, bias)?;
        let output = Tensor::empty_f32(self, [batch_size, weight.out_features()])?;
        let mut commands = self.begin_commands()?;
        commands.encode_linear_q4_f32(
            input.metal_buffer(),
            weight,
            bias.map(Tensor::metal_buffer),
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features,
                out_features: weight.out_features(),
                group_size: weight.group_size(),
                groups_per_row: weight.groups_per_row(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Optimized fused q4 linear path for Qwen/MLX group64 q4 projections.
    pub fn linear_q4_fused_optimized<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        bias: Option<&Tensor<'rt>>,
    ) -> Result<Tensor<'rt>> {
        let (batch_size, in_features) = validate_linear_q4_input(input, weight, bias)?;
        let output = Tensor::empty_f32(self, [batch_size, weight.out_features()])?;
        let mut commands = self.begin_commands()?;
        let dispatch = LinearQ4F32Dispatch {
            batch_size,
            in_features,
            out_features: weight.out_features(),
            group_size: weight.group_size(),
            groups_per_row: weight.groups_per_row(),
        };
        encode_linear_q4_f32_auto(
            &mut commands,
            input.metal_buffer(),
            weight,
            bias.map(Tensor::metal_buffer),
            output.metal_buffer(),
            dispatch,
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Large-batch q4 linear path using the dequantized f16 weight cache.
    pub fn linear_q4_f16_cached<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        bias: Option<&Tensor<'rt>>,
    ) -> Result<Tensor<'rt>> {
        let (batch_size, in_features) = validate_linear_q4_input(input, weight, bias)?;
        let output = Tensor::empty_f32(self, [batch_size, weight.out_features()])?;
        let mut commands = self.begin_commands()?;
        commands.encode_linear_q4_f16_cache_f32(
            input.metal_buffer(),
            weight,
            bias.map(Tensor::metal_buffer),
            None,
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features,
                out_features: weight.out_features(),
                group_size: weight.group_size(),
                groups_per_row: weight.groups_per_row(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Large-batch q4 linear path using the f16 cache and fused residual writeback.
    pub fn linear_q4_f16_cached_residual<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        residual: &Tensor<'rt>,
    ) -> Result<Tensor<'rt>> {
        let (batch_size, in_features) = validate_linear_q4_input(input, weight, None)?;
        ensure_f32(residual, "linear_q4 f16 cache residual")?;
        if residual.shape().dims() != [batch_size, weight.out_features()] {
            return Err(RuntimeError::new(format!(
                "linear_q4 f16 cache residual shape {:?} does not match output shape [{}, {}]",
                residual.shape().dims(),
                batch_size,
                weight.out_features()
            ))
            .into());
        }
        let output = Tensor::empty_f32(self, [batch_size, weight.out_features()])?;
        let mut commands = self.begin_commands()?;
        commands.encode_linear_q4_f16_cache_f32(
            input.metal_buffer(),
            weight,
            None,
            Some(residual.metal_buffer()),
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features,
                out_features: weight.out_features(),
                group_size: weight.group_size(),
                groups_per_row: weight.groups_per_row(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Large-batch q4 linear path through MPSMatrix using the f16 weight cache.
    pub fn linear_q4_f16_mps<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
    ) -> Result<Tensor<'rt>> {
        let (batch_size, in_features) = validate_linear_q4_input(input, weight, None)?;
        let output = Tensor::empty_f32(self, [batch_size, weight.out_features()])?;
        let mut commands = self.begin_commands()?;
        commands.encode_linear_q4_f16_mps_f32(
            input.metal_buffer(),
            weight,
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features,
                out_features: weight.out_features(),
                group_size: weight.group_size(),
                groups_per_row: weight.groups_per_row(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Optimized qmv_fast q4 projection with a same-shaped residual add fused into the writeback.
    pub fn linear_q4_fused_residual<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weight: &MetalQ4AffineMatrix<'rt>,
        residual: &Tensor<'rt>,
    ) -> Result<Tensor<'rt>> {
        let (batch_size, in_features) = validate_linear_q4_input(input, weight, None)?;
        ensure_f32(residual, "linear_q4 residual")?;
        if residual.shape().dims() != [batch_size, weight.out_features()] {
            return Err(RuntimeError::new(format!(
                "linear_q4 residual shape {:?} does not match output shape [{}, {}]",
                residual.shape().dims(),
                batch_size,
                weight.out_features()
            ))
            .into());
        }
        let output = Tensor::empty_f32(self, [batch_size, weight.out_features()])?;
        let mut commands = self.begin_commands()?;
        commands.encode_linear_q4_f32_qmv_fast_residual(
            input.metal_buffer(),
            weight,
            residual.metal_buffer(),
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features,
                out_features: weight.out_features(),
                group_size: weight.group_size(),
                groups_per_row: weight.groups_per_row(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Run multiple q4 linear projections over the same input in one command batch.
    pub fn linear_q4_fused_batch<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: &[&MetalQ4AffineMatrix<'rt>],
    ) -> Result<Vec<Tensor<'rt>>> {
        let first = weights
            .first()
            .ok_or_else(|| RuntimeError::new("linear_q4_fused_batch weights must not be empty"))?;
        let (batch_size, in_features) = validate_linear_q4_input(input, first, None)?;
        let mut outputs = Vec::with_capacity(weights.len());
        for weight in weights {
            validate_linear_q4_input(input, weight, None)?;
            outputs.push(Tensor::empty_f32(
                self,
                [batch_size, weight.out_features()],
            )?);
        }

        let mut commands = self.begin_commands()?;
        for (weight, output) in weights.iter().zip(outputs.iter()) {
            encode_linear_q4_f32_auto(
                &mut commands,
                input.metal_buffer(),
                weight,
                None,
                output.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size,
                    in_features,
                    out_features: weight.out_features(),
                    group_size: weight.group_size(),
                    groups_per_row: weight.groups_per_row(),
                },
            )?;
        }
        commands.commit_and_wait()?;
        Ok(outputs)
    }

    /// Fused q4 MLP path: gate/up q4 projections, SiLU multiply, and down q4 projection.
    pub fn mlp_q4_fused<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        gate: &MetalQ4AffineMatrix<'rt>,
        up: &MetalQ4AffineMatrix<'rt>,
        down: &MetalQ4AffineMatrix<'rt>,
    ) -> Result<Tensor<'rt>> {
        let (batch_size, in_features) = validate_linear_q4_input(input, gate, None)?;
        if up.in_features() != in_features {
            return Err(RuntimeError::new(format!(
                "mlp_q4 up in_features {} do not match input features {in_features}",
                up.in_features()
            ))
            .into());
        }
        if up.out_features() != gate.out_features() {
            return Err(RuntimeError::new(format!(
                "mlp_q4 up out_features {} do not match gate out_features {}",
                up.out_features(),
                gate.out_features()
            ))
            .into());
        }
        if down.in_features() != gate.out_features() {
            return Err(RuntimeError::new(format!(
                "mlp_q4 down in_features {} do not match intermediate features {}",
                down.in_features(),
                gate.out_features()
            ))
            .into());
        }

        let gate_output = Tensor::empty_f32(self, [batch_size, gate.out_features()])?;
        let up_output = Tensor::empty_f32(self, [batch_size, up.out_features()])?;
        let activated = Tensor::empty_f32(self, [batch_size, gate.out_features()])?;
        let output = Tensor::empty_f32(self, [batch_size, down.out_features()])?;
        let mut commands = self.begin_commands()?;
        encode_linear_q4_f32_auto(
            &mut commands,
            input.metal_buffer(),
            gate,
            None,
            gate_output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features,
                out_features: gate.out_features(),
                group_size: gate.group_size(),
                groups_per_row: gate.groups_per_row(),
            },
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            input.metal_buffer(),
            up,
            None,
            up_output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features,
                out_features: up.out_features(),
                group_size: up.group_size(),
                groups_per_row: up.groups_per_row(),
            },
        )?;
        commands.encode_silu_mul_f32(
            gate_output.metal_buffer(),
            up_output.metal_buffer(),
            activated.metal_buffer(),
            activated.element_count(),
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            activated.metal_buffer(),
            down,
            None,
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features: down.in_features(),
                out_features: down.out_features(),
                group_size: down.group_size(),
                groups_per_row: down.groups_per_row(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Fused q4 MLP path that reuses the gate buffer for the activated SwiGLU output.
    pub fn mlp_q4_fused_low_memory<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        gate: &MetalQ4AffineMatrix<'rt>,
        up: &MetalQ4AffineMatrix<'rt>,
        down: &MetalQ4AffineMatrix<'rt>,
    ) -> Result<Tensor<'rt>> {
        let (batch_size, in_features) = validate_linear_q4_input(input, gate, None)?;
        if up.in_features() != in_features {
            return Err(RuntimeError::new(format!(
                "mlp_q4 low-memory up in_features {} do not match input features {in_features}",
                up.in_features()
            ))
            .into());
        }
        if up.out_features() != gate.out_features() {
            return Err(RuntimeError::new(format!(
                "mlp_q4 low-memory up out_features {} do not match gate out_features {}",
                up.out_features(),
                gate.out_features()
            ))
            .into());
        }
        if down.in_features() != gate.out_features() {
            return Err(RuntimeError::new(format!(
                "mlp_q4 low-memory down in_features {} do not match intermediate features {}",
                down.in_features(),
                gate.out_features()
            ))
            .into());
        }

        let gate_and_activated = Tensor::empty_f32(self, [batch_size, gate.out_features()])?;
        let up_output = Tensor::empty_f32(self, [batch_size, up.out_features()])?;
        let output = Tensor::empty_f32(self, [batch_size, down.out_features()])?;
        let mut commands = self.begin_commands()?;
        encode_linear_q4_f32_auto(
            &mut commands,
            input.metal_buffer(),
            gate,
            None,
            gate_and_activated.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features,
                out_features: gate.out_features(),
                group_size: gate.group_size(),
                groups_per_row: gate.groups_per_row(),
            },
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            input.metal_buffer(),
            up,
            None,
            up_output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features,
                out_features: up.out_features(),
                group_size: up.group_size(),
                groups_per_row: up.groups_per_row(),
            },
        )?;
        commands.encode_silu_mul_f32(
            gate_and_activated.metal_buffer(),
            up_output.metal_buffer(),
            gate_and_activated.metal_buffer(),
            gate_and_activated.element_count(),
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            gate_and_activated.metal_buffer(),
            down,
            None,
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features: down.in_features(),
                out_features: down.out_features(),
                group_size: down.group_size(),
                groups_per_row: down.groups_per_row(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Run a complete Qwen linear-attention transformer block in one Metal command batch.
    ///
    /// This prefill path also writes the final recurrent state and hydrates the
    /// convolution history needed by later single-token decode steps.
    pub fn linear_attention_q4_block_prefill_fused_with_state<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: LinearAttentionQ4F32BlockWeights<'_, 'rt>,
        recurrent_state: &Tensor<'rt>,
        conv_history: &Tensor<'rt>,
        dispatch: LinearAttentionQ4F32Dispatch,
    ) -> Result<Tensor<'rt>> {
        let seq_len = validate_linear_attention_q4_prefill_inputs(
            input,
            weights,
            dispatch,
            recurrent_state,
            conv_history,
        )?;
        let q_rows = seq_len
            .checked_mul(dispatch.num_key_heads)
            .ok_or_else(|| RuntimeError::new("linear_attention prefill q row count overflow"))?;
        let v_rows = seq_len
            .checked_mul(dispatch.num_value_heads)
            .ok_or_else(|| {
                RuntimeError::new("linear_attention prefill value row count overflow")
            })?;
        let intermediate_size = weights.mlp_gate_proj.out_features();

        let attention_input = Tensor::empty_f32(self, [seq_len, dispatch.hidden_size])?;
        let qkv = Tensor::empty_f32(self, [seq_len, dispatch.qkv_features])?;
        let z = Tensor::empty_f32(self, [seq_len, dispatch.value_features])?;
        let a = Tensor::empty_f32(self, [seq_len, dispatch.num_value_heads])?;
        let b = Tensor::empty_f32(self, [seq_len, dispatch.num_value_heads])?;
        let conv_out = Tensor::empty_f32(self, [seq_len, dispatch.qkv_features])?;
        let q_raw = Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?;
        let k_raw = Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?;
        let v = Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?;
        let q = Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?;
        let k = Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?;
        let y = Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?;
        let normed = Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?;
        let gated_heads = Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?;
        let attention_residual = Tensor::empty_f32(self, [seq_len, dispatch.hidden_size])?;
        let mlp_input = Tensor::empty_f32(self, [seq_len, dispatch.hidden_size])?;
        let mlp_gate = Tensor::empty_f32(self, [seq_len, intermediate_size])?;
        let mlp_up = Tensor::empty_f32(self, [seq_len, intermediate_size])?;
        let mlp_activated = Tensor::empty_f32(self, [seq_len, intermediate_size])?;
        let output = Tensor::empty_f32(self, [seq_len, dispatch.hidden_size])?;

        let mut commands = self.begin_commands()?;
        commands.encode_rms_norm_f32(
            input.metal_buffer(),
            weights.input_layernorm_weight.metal_buffer(),
            attention_input.metal_buffer(),
            seq_len,
            dispatch.hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            attention_input.metal_buffer(),
            weights.in_proj_qkv,
            None,
            qkv.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: dispatch.hidden_size,
                out_features: weights.in_proj_qkv.out_features(),
                group_size: weights.in_proj_qkv.group_size(),
                groups_per_row: weights.in_proj_qkv.groups_per_row(),
            },
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            attention_input.metal_buffer(),
            weights.in_proj_z,
            None,
            z.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: dispatch.hidden_size,
                out_features: weights.in_proj_z.out_features(),
                group_size: weights.in_proj_z.group_size(),
                groups_per_row: weights.in_proj_z.groups_per_row(),
            },
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            attention_input.metal_buffer(),
            weights.in_proj_a,
            None,
            a.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: dispatch.hidden_size,
                out_features: weights.in_proj_a.out_features(),
                group_size: weights.in_proj_a.group_size(),
                groups_per_row: weights.in_proj_a.groups_per_row(),
            },
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            attention_input.metal_buffer(),
            weights.in_proj_b,
            None,
            b.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: dispatch.hidden_size,
                out_features: weights.in_proj_b.out_features(),
                group_size: weights.in_proj_b.group_size(),
                groups_per_row: weights.in_proj_b.groups_per_row(),
            },
        )?;
        commands.encode_depthwise_causal_conv1d_silu_f32(
            qkv.metal_buffer(),
            weights.conv1d_weight.metal_buffer(),
            conv_out.metal_buffer(),
            DepthwiseConv1dF32Dispatch {
                seq_len,
                channels: dispatch.qkv_features,
                kernel_dim: dispatch.conv_kernel_dim,
            },
        )?;
        commands.encode_split_qkv_f32(
            conv_out.metal_buffer(),
            q_raw.metal_buffer(),
            k_raw.metal_buffer(),
            v.metal_buffer(),
            SplitQkvF32Dispatch {
                seq_len,
                num_key_heads: dispatch.num_key_heads,
                num_value_heads: dispatch.num_value_heads,
                key_head_dim: dispatch.key_head_dim,
                value_head_dim: dispatch.value_head_dim,
            },
        )?;
        commands.encode_rms_norm_f32(
            q_raw.metal_buffer(),
            weights.q_norm_weight.metal_buffer(),
            q.metal_buffer(),
            q_rows,
            dispatch.key_head_dim,
            1.0e-6,
        )?;
        commands.encode_rms_norm_f32(
            k_raw.metal_buffer(),
            weights.k_norm_weight.metal_buffer(),
            k.metal_buffer(),
            q_rows,
            dispatch.key_head_dim,
            1.0e-6,
        )?;
        commands.encode_gated_delta_with_state_f32(
            GatedDeltaWithStateF32Buffers {
                q: q.metal_buffer(),
                k: k.metal_buffer(),
                v: v.metal_buffer(),
                a: a.metal_buffer(),
                b: b.metal_buffer(),
                a_log: weights.a_log.metal_buffer(),
                dt_bias: weights.dt_bias.metal_buffer(),
                state: recurrent_state.metal_buffer(),
                output: y.metal_buffer(),
            },
            GatedDeltaF32Dispatch {
                seq_len,
                num_key_heads: dispatch.num_key_heads,
                num_value_heads: dispatch.num_value_heads,
                key_head_dim: dispatch.key_head_dim,
                value_head_dim: dispatch.value_head_dim,
            },
        )?;
        let history_len = seq_len.min(dispatch.conv_kernel_dim - 1);
        if history_len > 0 {
            let source_start = (seq_len - history_len) * dispatch.qkv_features;
            commands.encode_copy_f32(
                qkv.metal_buffer(),
                conv_history.metal_buffer(),
                source_start,
                0,
                history_len * dispatch.qkv_features,
            )?;
        }
        commands.encode_rms_norm_f32(
            y.metal_buffer(),
            weights.linear_attn_norm_weight.metal_buffer(),
            normed.metal_buffer(),
            v_rows,
            dispatch.value_head_dim,
            dispatch.rms_norm_epsilon,
        )?;
        commands.encode_silu_mul_f32(
            z.metal_buffer(),
            normed.metal_buffer(),
            gated_heads.metal_buffer(),
            gated_heads.element_count(),
        )?;
        encode_linear_q4_f32_auto_residual(
            &mut commands,
            gated_heads.metal_buffer(),
            weights.out_proj,
            input.metal_buffer(),
            attention_residual.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: dispatch.value_features,
                out_features: weights.out_proj.out_features(),
                group_size: weights.out_proj.group_size(),
                groups_per_row: weights.out_proj.groups_per_row(),
            },
        )?;
        commands.encode_rms_norm_f32(
            attention_residual.metal_buffer(),
            weights.post_attention_layernorm_weight.metal_buffer(),
            mlp_input.metal_buffer(),
            seq_len,
            dispatch.hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            mlp_input.metal_buffer(),
            weights.mlp_gate_proj,
            None,
            mlp_gate.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: dispatch.hidden_size,
                out_features: weights.mlp_gate_proj.out_features(),
                group_size: weights.mlp_gate_proj.group_size(),
                groups_per_row: weights.mlp_gate_proj.groups_per_row(),
            },
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            mlp_input.metal_buffer(),
            weights.mlp_up_proj,
            None,
            mlp_up.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: dispatch.hidden_size,
                out_features: weights.mlp_up_proj.out_features(),
                group_size: weights.mlp_up_proj.group_size(),
                groups_per_row: weights.mlp_up_proj.groups_per_row(),
            },
        )?;
        commands.encode_silu_mul_f32(
            mlp_gate.metal_buffer(),
            mlp_up.metal_buffer(),
            mlp_activated.metal_buffer(),
            mlp_activated.element_count(),
        )?;
        encode_linear_q4_f32_auto_residual(
            &mut commands,
            mlp_activated.metal_buffer(),
            weights.mlp_down_proj,
            attention_residual.metal_buffer(),
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: intermediate_size,
                out_features: weights.mlp_down_proj.out_features(),
                group_size: weights.mlp_down_proj.group_size(),
                groups_per_row: weights.mlp_down_proj.groups_per_row(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Allocate scratch tensors for repeated Qwen linear-attention prefill.
    pub fn linear_attention_q4_prefill_scratch<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: LinearAttentionQ4F32BlockWeights<'_, 'rt>,
        recurrent_state: &Tensor<'rt>,
        conv_history: &Tensor<'rt>,
        dispatch: LinearAttentionQ4F32Dispatch,
    ) -> Result<LinearAttentionQ4F32PrefillScratch<'rt>> {
        let seq_len = validate_linear_attention_q4_prefill_inputs(
            input,
            weights,
            dispatch,
            recurrent_state,
            conv_history,
        )?;
        let q_rows = seq_len
            .checked_mul(dispatch.num_key_heads)
            .ok_or_else(|| RuntimeError::new("linear_attention prefill q row count overflow"))?;
        let v_rows = seq_len
            .checked_mul(dispatch.num_value_heads)
            .ok_or_else(|| {
                RuntimeError::new("linear_attention prefill value row count overflow")
            })?;
        let intermediate_size = weights.mlp_gate_proj.out_features();
        let hidden_elements = seq_len
            .checked_mul(dispatch.hidden_size)
            .ok_or_else(|| RuntimeError::new("linear_attention prefill hidden element overflow"))?;
        let gate_up_features = intermediate_size.checked_mul(2).ok_or_else(|| {
            RuntimeError::new("linear_attention prefill gate/up feature overflow")
        })?;
        let input_projection_features = dispatch
            .qkv_features
            .checked_add(dispatch.value_features)
            .and_then(|value| value.checked_add(dispatch.num_value_heads))
            .and_then(|value| value.checked_add(dispatch.num_value_heads))
            .ok_or_else(|| {
                RuntimeError::new("linear_attention prefill input projection feature overflow")
            })?;
        let use_input_concat = weights.in_proj_concat.is_some() && seq_len >= 64;
        let use_mlp_concat = weights.mlp_gate_up_proj.is_some() && seq_len >= 64;
        Ok(LinearAttentionQ4F32PrefillScratch {
            attention_input: Tensor::empty_f32(self, [seq_len, dispatch.hidden_size])?,
            attention_input_f16: if use_input_concat {
                Some(self.alloc_buffer(f16_byte_len(
                    hidden_elements,
                    "linear_attention prefill attention_input f16",
                )?)?)
            } else {
                None
            },
            input_proj_concat: if use_input_concat {
                Some(Tensor::empty_f32(
                    self,
                    [seq_len, input_projection_features],
                )?)
            } else {
                None
            },
            qkv: Tensor::empty_f32(self, [seq_len, dispatch.qkv_features])?,
            z: Tensor::empty_f32(self, [seq_len, dispatch.value_features])?,
            a: Tensor::empty_f32(self, [seq_len, dispatch.num_value_heads])?,
            b: Tensor::empty_f32(self, [seq_len, dispatch.num_value_heads])?,
            gate_decay: Tensor::empty_f32(self, [seq_len, dispatch.num_value_heads])?,
            gate_beta: Tensor::empty_f32(self, [seq_len, dispatch.num_value_heads])?,
            conv_out: Tensor::empty_f32(self, [seq_len, dispatch.qkv_features])?,
            q_raw: Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?,
            k_raw: Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?,
            v: Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?,
            q: Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?,
            k: Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?,
            y: Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?,
            normed: Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?,
            attention_residual: Tensor::empty_f32(self, [seq_len, dispatch.hidden_size])?,
            mlp_input: Tensor::empty_f32(self, [seq_len, dispatch.hidden_size])?,
            mlp_input_f16: if use_mlp_concat {
                Some(self.alloc_buffer(f16_byte_len(
                    hidden_elements,
                    "linear_attention prefill mlp_input f16",
                )?)?)
            } else {
                None
            },
            mlp_gate_up: if use_mlp_concat {
                Some(Tensor::empty_f32(self, [seq_len, gate_up_features])?)
            } else {
                None
            },
            mlp_gate: Tensor::empty_f32(self, [seq_len, intermediate_size])?,
            mlp_up: if use_mlp_concat {
                None
            } else {
                Some(Tensor::empty_f32(self, [seq_len, intermediate_size])?)
            },
            block_output: Tensor::empty_f32(self, [seq_len, dispatch.hidden_size])?,
        })
    }

    /// Encode a complete Qwen linear-attention prefill block into an existing command batch.
    pub fn encode_linear_attention_q4_block_prefill_fused_with_scratch_and_state<'rt>(
        &'rt self,
        commands: &mut CommandBatch<'rt>,
        inputs: LinearAttentionQ4F32PrefillEncodeInputs<'_, 'rt>,
    ) -> Result<()> {
        let LinearAttentionQ4F32PrefillEncodeInputs {
            input,
            output,
            weights,
            recurrent_state,
            conv_history,
            dispatch,
            scratch,
        } = inputs;
        let seq_len = validate_linear_attention_q4_prefill_inputs(
            input,
            weights,
            dispatch,
            recurrent_state,
            conv_history,
        )?;
        validate_linear_attention_q4_prefill_scratch(scratch, weights, dispatch)?;
        if output.shape().dims() != [seq_len, dispatch.hidden_size] {
            return Err(RuntimeError::new(format!(
                "linear_attention prefill output shape {:?} does not match expected [{seq_len}, {}]",
                output.shape().dims(),
                dispatch.hidden_size
            ))
            .into());
        }
        let q_rows = seq_len
            .checked_mul(dispatch.num_key_heads)
            .ok_or_else(|| RuntimeError::new("linear_attention prefill q row count overflow"))?;
        let v_rows = seq_len
            .checked_mul(dispatch.num_value_heads)
            .ok_or_else(|| {
                RuntimeError::new("linear_attention prefill value row count overflow")
            })?;
        let intermediate_size = weights.mlp_gate_proj.out_features();
        let hidden_elements = seq_len
            .checked_mul(dispatch.hidden_size)
            .ok_or_else(|| RuntimeError::new("linear_attention prefill hidden element overflow"))?;
        commands.encode_rms_norm_f32(
            input.metal_buffer(),
            weights.input_layernorm_weight.metal_buffer(),
            scratch.attention_input.metal_buffer(),
            seq_len,
            dispatch.hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        if let Some(in_proj_concat) = weights.in_proj_concat.filter(|_| seq_len >= 64) {
            let attention_input_f16 = scratch.attention_input_f16.as_ref().ok_or_else(|| {
                RuntimeError::new("linear_attention scratch attention_input_f16 buffer is missing")
            })?;
            let input_proj_concat = scratch.input_proj_concat.as_ref().ok_or_else(|| {
                RuntimeError::new("linear_attention scratch input_proj_concat buffer is missing")
            })?;
            commands.encode_f32_to_f16(
                scratch.attention_input.metal_buffer(),
                attention_input_f16,
                hidden_elements,
            )?;
            commands.encode_linear_f16_input_mps_f32(
                attention_input_f16,
                in_proj_concat,
                input_proj_concat.metal_buffer(),
                LinearF16F32Dispatch {
                    batch_size: seq_len,
                    in_features: dispatch.hidden_size,
                    out_features: in_proj_concat.out_features(),
                },
            )?;
            commands.encode_split_linear_attention_projections_f32(
                input_proj_concat.metal_buffer(),
                scratch.qkv.metal_buffer(),
                scratch.z.metal_buffer(),
                scratch.a.metal_buffer(),
                scratch.b.metal_buffer(),
                SplitLinearAttentionProjectionsF32Dispatch {
                    seq_len,
                    qkv_features: dispatch.qkv_features,
                    z_features: dispatch.value_features,
                    a_features: dispatch.num_value_heads,
                    b_features: dispatch.num_value_heads,
                },
            )?;
        } else {
            encode_linear_q4_f32_auto(
                commands,
                scratch.attention_input.metal_buffer(),
                weights.in_proj_qkv,
                None,
                scratch.qkv.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: dispatch.hidden_size,
                    out_features: weights.in_proj_qkv.out_features(),
                    group_size: weights.in_proj_qkv.group_size(),
                    groups_per_row: weights.in_proj_qkv.groups_per_row(),
                },
            )?;
            encode_linear_q4_f32_auto(
                commands,
                scratch.attention_input.metal_buffer(),
                weights.in_proj_z,
                None,
                scratch.z.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: dispatch.hidden_size,
                    out_features: weights.in_proj_z.out_features(),
                    group_size: weights.in_proj_z.group_size(),
                    groups_per_row: weights.in_proj_z.groups_per_row(),
                },
            )?;
            encode_linear_q4_f32_auto(
                commands,
                scratch.attention_input.metal_buffer(),
                weights.in_proj_a,
                None,
                scratch.a.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: dispatch.hidden_size,
                    out_features: weights.in_proj_a.out_features(),
                    group_size: weights.in_proj_a.group_size(),
                    groups_per_row: weights.in_proj_a.groups_per_row(),
                },
            )?;
            encode_linear_q4_f32_auto(
                commands,
                scratch.attention_input.metal_buffer(),
                weights.in_proj_b,
                None,
                scratch.b.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: dispatch.hidden_size,
                    out_features: weights.in_proj_b.out_features(),
                    group_size: weights.in_proj_b.group_size(),
                    groups_per_row: weights.in_proj_b.groups_per_row(),
                },
            )?;
        }
        commands.encode_depthwise_causal_conv1d_silu_f32(
            scratch.qkv.metal_buffer(),
            weights.conv1d_weight.metal_buffer(),
            scratch.conv_out.metal_buffer(),
            DepthwiseConv1dF32Dispatch {
                seq_len,
                channels: dispatch.qkv_features,
                kernel_dim: dispatch.conv_kernel_dim,
            },
        )?;
        commands.encode_split_qkv_f32(
            scratch.conv_out.metal_buffer(),
            scratch.q_raw.metal_buffer(),
            scratch.k_raw.metal_buffer(),
            scratch.v.metal_buffer(),
            SplitQkvF32Dispatch {
                seq_len,
                num_key_heads: dispatch.num_key_heads,
                num_value_heads: dispatch.num_value_heads,
                key_head_dim: dispatch.key_head_dim,
                value_head_dim: dispatch.value_head_dim,
            },
        )?;
        commands.encode_rms_norm_f32(
            scratch.q_raw.metal_buffer(),
            weights.q_norm_weight.metal_buffer(),
            scratch.q.metal_buffer(),
            q_rows,
            dispatch.key_head_dim,
            1.0e-6,
        )?;
        commands.encode_rms_norm_f32(
            scratch.k_raw.metal_buffer(),
            weights.k_norm_weight.metal_buffer(),
            scratch.k.metal_buffer(),
            q_rows,
            dispatch.key_head_dim,
            1.0e-6,
        )?;
        commands.encode_gated_delta_params_f32(
            GatedDeltaParamsF32Buffers {
                a: scratch.a.metal_buffer(),
                b: scratch.b.metal_buffer(),
                a_log: weights.a_log.metal_buffer(),
                dt_bias: weights.dt_bias.metal_buffer(),
                decay: scratch.gate_decay.metal_buffer(),
                beta: scratch.gate_beta.metal_buffer(),
            },
            GatedDeltaParamsF32Dispatch {
                seq_len,
                num_value_heads: dispatch.num_value_heads,
            },
        )?;
        commands.encode_gated_delta_with_state_precomputed_f32(
            GatedDeltaPrecomputedWithStateF32Buffers {
                q: scratch.q.metal_buffer(),
                k: scratch.k.metal_buffer(),
                v: scratch.v.metal_buffer(),
                decay: scratch.gate_decay.metal_buffer(),
                beta: scratch.gate_beta.metal_buffer(),
                state: recurrent_state.metal_buffer(),
                output: scratch.y.metal_buffer(),
            },
            GatedDeltaF32Dispatch {
                seq_len,
                num_key_heads: dispatch.num_key_heads,
                num_value_heads: dispatch.num_value_heads,
                key_head_dim: dispatch.key_head_dim,
                value_head_dim: dispatch.value_head_dim,
            },
        )?;
        let history_len = seq_len.min(dispatch.conv_kernel_dim - 1);
        if history_len > 0 {
            let source_start = (seq_len - history_len) * dispatch.qkv_features;
            commands.encode_copy_f32(
                scratch.qkv.metal_buffer(),
                conv_history.metal_buffer(),
                source_start,
                0,
                history_len * dispatch.qkv_features,
            )?;
        }
        commands.encode_rms_norm_f32(
            scratch.y.metal_buffer(),
            weights.linear_attn_norm_weight.metal_buffer(),
            scratch.normed.metal_buffer(),
            v_rows,
            dispatch.value_head_dim,
            dispatch.rms_norm_epsilon,
        )?;
        commands.encode_silu_mul_f32(
            scratch.z.metal_buffer(),
            scratch.normed.metal_buffer(),
            scratch.normed.metal_buffer(),
            scratch.normed.element_count(),
        )?;
        encode_linear_q4_f32_auto_residual(
            commands,
            scratch.normed.metal_buffer(),
            weights.out_proj,
            input.metal_buffer(),
            scratch.attention_residual.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: dispatch.value_features,
                out_features: weights.out_proj.out_features(),
                group_size: weights.out_proj.group_size(),
                groups_per_row: weights.out_proj.groups_per_row(),
            },
        )?;
        commands.encode_rms_norm_f32(
            scratch.attention_residual.metal_buffer(),
            weights.post_attention_layernorm_weight.metal_buffer(),
            scratch.mlp_input.metal_buffer(),
            seq_len,
            dispatch.hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        if let Some(gate_up_proj) = weights.mlp_gate_up_proj.filter(|_| seq_len >= 64) {
            let mlp_input_f16 = scratch.mlp_input_f16.as_ref().ok_or_else(|| {
                RuntimeError::new("linear_attention scratch mlp_input_f16 buffer is missing")
            })?;
            let mlp_gate_up = scratch.mlp_gate_up.as_ref().ok_or_else(|| {
                RuntimeError::new("linear_attention scratch mlp_gate_up buffer is missing")
            })?;
            commands.encode_f32_to_f16(
                scratch.mlp_input.metal_buffer(),
                mlp_input_f16,
                hidden_elements,
            )?;
            commands.encode_linear_f16_input_mps_f32(
                mlp_input_f16,
                gate_up_proj,
                mlp_gate_up.metal_buffer(),
                LinearF16F32Dispatch {
                    batch_size: seq_len,
                    in_features: dispatch.hidden_size,
                    out_features: gate_up_proj.out_features(),
                },
            )?;
            commands.encode_silu_mul_split_f32(
                mlp_gate_up.metal_buffer(),
                scratch.mlp_gate.metal_buffer(),
                SiluMulSplitF32Dispatch {
                    batch_size: seq_len,
                    features: intermediate_size,
                },
            )?;
        } else {
            let mlp_up = scratch.mlp_up.as_ref().ok_or_else(|| {
                RuntimeError::new("linear_attention scratch mlp_up fallback buffer is missing")
            })?;
            encode_linear_q4_f32_auto(
                commands,
                scratch.mlp_input.metal_buffer(),
                weights.mlp_gate_proj,
                None,
                scratch.mlp_gate.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: dispatch.hidden_size,
                    out_features: weights.mlp_gate_proj.out_features(),
                    group_size: weights.mlp_gate_proj.group_size(),
                    groups_per_row: weights.mlp_gate_proj.groups_per_row(),
                },
            )?;
            encode_linear_q4_f32_auto(
                commands,
                scratch.mlp_input.metal_buffer(),
                weights.mlp_up_proj,
                None,
                mlp_up.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: dispatch.hidden_size,
                    out_features: weights.mlp_up_proj.out_features(),
                    group_size: weights.mlp_up_proj.group_size(),
                    groups_per_row: weights.mlp_up_proj.groups_per_row(),
                },
            )?;
            commands.encode_silu_mul_f32(
                scratch.mlp_gate.metal_buffer(),
                mlp_up.metal_buffer(),
                scratch.mlp_gate.metal_buffer(),
                scratch.mlp_gate.element_count(),
            )?;
        }
        encode_linear_q4_f32_auto_residual(
            commands,
            scratch.mlp_gate.metal_buffer(),
            weights.mlp_down_proj,
            scratch.attention_residual.metal_buffer(),
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: intermediate_size,
                out_features: weights.mlp_down_proj.out_features(),
                group_size: weights.mlp_down_proj.group_size(),
                groups_per_row: weights.mlp_down_proj.groups_per_row(),
            },
        )?;
        Ok(())
    }

    /// Profile a Qwen linear-attention prefill block using preallocated scratch tensors.
    ///
    /// This method intentionally commits after each logical stage so the timings
    /// are useful for bottleneck attribution rather than throughput measurement.
    pub fn profile_linear_attention_q4_block_prefill_fused_with_scratch_and_state<'rt>(
        &'rt self,
        inputs: LinearAttentionQ4F32PrefillEncodeInputs<'_, 'rt>,
    ) -> Result<LinearAttentionQ4F32PrefillProfile> {
        let LinearAttentionQ4F32PrefillEncodeInputs {
            input,
            output,
            weights,
            recurrent_state,
            conv_history,
            dispatch,
            scratch,
        } = inputs;
        let seq_len = validate_linear_attention_q4_prefill_inputs(
            input,
            weights,
            dispatch,
            recurrent_state,
            conv_history,
        )?;
        validate_linear_attention_q4_prefill_scratch(scratch, weights, dispatch)?;
        if output.shape().dims() != [seq_len, dispatch.hidden_size] {
            return Err(RuntimeError::new(format!(
                "linear_attention profile output shape {:?} does not match expected [{seq_len}, {}]",
                output.shape().dims(),
                dispatch.hidden_size
            ))
            .into());
        }
        let q_rows = seq_len
            .checked_mul(dispatch.num_key_heads)
            .ok_or_else(|| RuntimeError::new("linear_attention profile q row count overflow"))?;
        let v_rows = seq_len
            .checked_mul(dispatch.num_value_heads)
            .ok_or_else(|| {
                RuntimeError::new("linear_attention profile value row count overflow")
            })?;
        let intermediate_size = weights.mlp_gate_proj.out_features();
        let hidden_elements = seq_len
            .checked_mul(dispatch.hidden_size)
            .ok_or_else(|| RuntimeError::new("linear_attention profile hidden element overflow"))?;
        let mut steps = Vec::with_capacity(12);

        profile_command_step(self, &mut steps, "attention_rms_norm", |commands| {
            commands.encode_rms_norm_f32(
                input.metal_buffer(),
                weights.input_layernorm_weight.metal_buffer(),
                scratch.attention_input.metal_buffer(),
                seq_len,
                dispatch.hidden_size,
                dispatch.rms_norm_epsilon,
            )?;
            Ok(())
        })?;

        profile_command_step(self, &mut steps, "input_projections", |commands| {
            if let Some(in_proj_concat) = weights.in_proj_concat.filter(|_| seq_len >= 64) {
                let attention_input_f16 =
                    scratch.attention_input_f16.as_ref().ok_or_else(|| {
                        RuntimeError::new(
                            "linear_attention profile attention_input_f16 buffer is missing",
                        )
                    })?;
                let input_proj_concat = scratch.input_proj_concat.as_ref().ok_or_else(|| {
                    RuntimeError::new(
                        "linear_attention profile input_proj_concat buffer is missing",
                    )
                })?;
                commands.encode_f32_to_f16(
                    scratch.attention_input.metal_buffer(),
                    attention_input_f16,
                    hidden_elements,
                )?;
                commands.encode_linear_f16_input_mps_f32(
                    attention_input_f16,
                    in_proj_concat,
                    input_proj_concat.metal_buffer(),
                    LinearF16F32Dispatch {
                        batch_size: seq_len,
                        in_features: dispatch.hidden_size,
                        out_features: in_proj_concat.out_features(),
                    },
                )?;
                commands.encode_split_linear_attention_projections_f32(
                    input_proj_concat.metal_buffer(),
                    scratch.qkv.metal_buffer(),
                    scratch.z.metal_buffer(),
                    scratch.a.metal_buffer(),
                    scratch.b.metal_buffer(),
                    SplitLinearAttentionProjectionsF32Dispatch {
                        seq_len,
                        qkv_features: dispatch.qkv_features,
                        z_features: dispatch.value_features,
                        a_features: dispatch.num_value_heads,
                        b_features: dispatch.num_value_heads,
                    },
                )?;
            } else {
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.attention_input.metal_buffer(),
                    weights.in_proj_qkv,
                    None,
                    scratch.qkv.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: dispatch.hidden_size,
                        out_features: weights.in_proj_qkv.out_features(),
                        group_size: weights.in_proj_qkv.group_size(),
                        groups_per_row: weights.in_proj_qkv.groups_per_row(),
                    },
                )?;
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.attention_input.metal_buffer(),
                    weights.in_proj_z,
                    None,
                    scratch.z.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: dispatch.hidden_size,
                        out_features: weights.in_proj_z.out_features(),
                        group_size: weights.in_proj_z.group_size(),
                        groups_per_row: weights.in_proj_z.groups_per_row(),
                    },
                )?;
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.attention_input.metal_buffer(),
                    weights.in_proj_a,
                    None,
                    scratch.a.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: dispatch.hidden_size,
                        out_features: weights.in_proj_a.out_features(),
                        group_size: weights.in_proj_a.group_size(),
                        groups_per_row: weights.in_proj_a.groups_per_row(),
                    },
                )?;
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.attention_input.metal_buffer(),
                    weights.in_proj_b,
                    None,
                    scratch.b.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: dispatch.hidden_size,
                        out_features: weights.in_proj_b.out_features(),
                        group_size: weights.in_proj_b.group_size(),
                        groups_per_row: weights.in_proj_b.groups_per_row(),
                    },
                )?;
            }
            Ok(())
        })?;

        profile_command_step(self, &mut steps, "conv_split_qkv", |commands| {
            commands.encode_depthwise_causal_conv1d_silu_f32(
                scratch.qkv.metal_buffer(),
                weights.conv1d_weight.metal_buffer(),
                scratch.conv_out.metal_buffer(),
                DepthwiseConv1dF32Dispatch {
                    seq_len,
                    channels: dispatch.qkv_features,
                    kernel_dim: dispatch.conv_kernel_dim,
                },
            )?;
            commands.encode_split_qkv_f32(
                scratch.conv_out.metal_buffer(),
                scratch.q_raw.metal_buffer(),
                scratch.k_raw.metal_buffer(),
                scratch.v.metal_buffer(),
                SplitQkvF32Dispatch {
                    seq_len,
                    num_key_heads: dispatch.num_key_heads,
                    num_value_heads: dispatch.num_value_heads,
                    key_head_dim: dispatch.key_head_dim,
                    value_head_dim: dispatch.value_head_dim,
                },
            )?;
            Ok(())
        })?;

        profile_command_step(self, &mut steps, "qk_rms_norm", |commands| {
            commands.encode_rms_norm_f32(
                scratch.q_raw.metal_buffer(),
                weights.q_norm_weight.metal_buffer(),
                scratch.q.metal_buffer(),
                q_rows,
                dispatch.key_head_dim,
                1.0e-6,
            )?;
            commands.encode_rms_norm_f32(
                scratch.k_raw.metal_buffer(),
                weights.k_norm_weight.metal_buffer(),
                scratch.k.metal_buffer(),
                q_rows,
                dispatch.key_head_dim,
                1.0e-6,
            )?;
            Ok(())
        })?;

        profile_command_step(self, &mut steps, "gated_delta_params", |commands| {
            commands.encode_gated_delta_params_f32(
                GatedDeltaParamsF32Buffers {
                    a: scratch.a.metal_buffer(),
                    b: scratch.b.metal_buffer(),
                    a_log: weights.a_log.metal_buffer(),
                    dt_bias: weights.dt_bias.metal_buffer(),
                    decay: scratch.gate_decay.metal_buffer(),
                    beta: scratch.gate_beta.metal_buffer(),
                },
                GatedDeltaParamsF32Dispatch {
                    seq_len,
                    num_value_heads: dispatch.num_value_heads,
                },
            )?;
            Ok(())
        })?;

        profile_command_step(self, &mut steps, "gated_delta", |commands| {
            commands.encode_gated_delta_with_state_precomputed_f32(
                GatedDeltaPrecomputedWithStateF32Buffers {
                    q: scratch.q.metal_buffer(),
                    k: scratch.k.metal_buffer(),
                    v: scratch.v.metal_buffer(),
                    decay: scratch.gate_decay.metal_buffer(),
                    beta: scratch.gate_beta.metal_buffer(),
                    state: recurrent_state.metal_buffer(),
                    output: scratch.y.metal_buffer(),
                },
                GatedDeltaF32Dispatch {
                    seq_len,
                    num_key_heads: dispatch.num_key_heads,
                    num_value_heads: dispatch.num_value_heads,
                    key_head_dim: dispatch.key_head_dim,
                    value_head_dim: dispatch.value_head_dim,
                },
            )?;
            Ok(())
        })?;

        let history_len = seq_len.min(dispatch.conv_kernel_dim - 1);
        if history_len > 0 {
            profile_command_step(self, &mut steps, "conv_history_copy", |commands| {
                let source_start = (seq_len - history_len) * dispatch.qkv_features;
                commands.encode_copy_f32(
                    scratch.qkv.metal_buffer(),
                    conv_history.metal_buffer(),
                    source_start,
                    0,
                    history_len * dispatch.qkv_features,
                )?;
                Ok(())
            })?;
        }

        profile_command_step(self, &mut steps, "linear_norm_gate", |commands| {
            commands.encode_rms_norm_f32(
                scratch.y.metal_buffer(),
                weights.linear_attn_norm_weight.metal_buffer(),
                scratch.normed.metal_buffer(),
                v_rows,
                dispatch.value_head_dim,
                dispatch.rms_norm_epsilon,
            )?;
            commands.encode_silu_mul_f32(
                scratch.z.metal_buffer(),
                scratch.normed.metal_buffer(),
                scratch.normed.metal_buffer(),
                scratch.normed.element_count(),
            )?;
            Ok(())
        })?;

        profile_command_step(self, &mut steps, "out_proj_residual", |commands| {
            encode_linear_q4_f32_auto_residual(
                commands,
                scratch.normed.metal_buffer(),
                weights.out_proj,
                input.metal_buffer(),
                scratch.attention_residual.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: dispatch.value_features,
                    out_features: weights.out_proj.out_features(),
                    group_size: weights.out_proj.group_size(),
                    groups_per_row: weights.out_proj.groups_per_row(),
                },
            )?;
            Ok(())
        })?;

        profile_command_step(self, &mut steps, "post_attention_rms_norm", |commands| {
            commands.encode_rms_norm_f32(
                scratch.attention_residual.metal_buffer(),
                weights.post_attention_layernorm_weight.metal_buffer(),
                scratch.mlp_input.metal_buffer(),
                seq_len,
                dispatch.hidden_size,
                dispatch.rms_norm_epsilon,
            )?;
            Ok(())
        })?;

        profile_command_step(self, &mut steps, "mlp_gate_up", |commands| {
            if let Some(gate_up_proj) = weights.mlp_gate_up_proj.filter(|_| seq_len >= 64) {
                let mlp_input_f16 = scratch.mlp_input_f16.as_ref().ok_or_else(|| {
                    RuntimeError::new("linear_attention profile mlp_input_f16 buffer is missing")
                })?;
                let mlp_gate_up = scratch.mlp_gate_up.as_ref().ok_or_else(|| {
                    RuntimeError::new("linear_attention profile mlp_gate_up buffer is missing")
                })?;
                commands.encode_f32_to_f16(
                    scratch.mlp_input.metal_buffer(),
                    mlp_input_f16,
                    hidden_elements,
                )?;
                commands.encode_linear_f16_input_mps_f32(
                    mlp_input_f16,
                    gate_up_proj,
                    mlp_gate_up.metal_buffer(),
                    LinearF16F32Dispatch {
                        batch_size: seq_len,
                        in_features: dispatch.hidden_size,
                        out_features: gate_up_proj.out_features(),
                    },
                )?;
                commands.encode_silu_mul_split_f32(
                    mlp_gate_up.metal_buffer(),
                    scratch.mlp_gate.metal_buffer(),
                    SiluMulSplitF32Dispatch {
                        batch_size: seq_len,
                        features: intermediate_size,
                    },
                )?;
            } else {
                let mlp_up = scratch.mlp_up.as_ref().ok_or_else(|| {
                    RuntimeError::new("linear_attention profile mlp_up fallback buffer is missing")
                })?;
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.mlp_input.metal_buffer(),
                    weights.mlp_gate_proj,
                    None,
                    scratch.mlp_gate.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: dispatch.hidden_size,
                        out_features: weights.mlp_gate_proj.out_features(),
                        group_size: weights.mlp_gate_proj.group_size(),
                        groups_per_row: weights.mlp_gate_proj.groups_per_row(),
                    },
                )?;
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.mlp_input.metal_buffer(),
                    weights.mlp_up_proj,
                    None,
                    mlp_up.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: dispatch.hidden_size,
                        out_features: weights.mlp_up_proj.out_features(),
                        group_size: weights.mlp_up_proj.group_size(),
                        groups_per_row: weights.mlp_up_proj.groups_per_row(),
                    },
                )?;
                commands.encode_silu_mul_f32(
                    scratch.mlp_gate.metal_buffer(),
                    mlp_up.metal_buffer(),
                    scratch.mlp_gate.metal_buffer(),
                    scratch.mlp_gate.element_count(),
                )?;
            }
            Ok(())
        })?;

        profile_command_step(self, &mut steps, "mlp_down_residual", |commands| {
            encode_linear_q4_f32_auto_residual(
                commands,
                scratch.mlp_gate.metal_buffer(),
                weights.mlp_down_proj,
                scratch.attention_residual.metal_buffer(),
                output.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: intermediate_size,
                    out_features: weights.mlp_down_proj.out_features(),
                    group_size: weights.mlp_down_proj.group_size(),
                    groups_per_row: weights.mlp_down_proj.groups_per_row(),
                },
            )?;
            Ok(())
        })?;

        Ok(LinearAttentionQ4F32PrefillProfile { steps })
    }

    /// Run a single-token Qwen linear-attention decode block in one Metal command batch.
    ///
    /// The decode convolution kernel updates `conv_history`; the gated-delta
    /// step updates `recurrent_state`.
    pub fn linear_attention_q4_block_decode_fused_with_state<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: LinearAttentionQ4F32BlockWeights<'_, 'rt>,
        recurrent_state: &Tensor<'rt>,
        conv_history: &Tensor<'rt>,
        history_len: usize,
        dispatch: LinearAttentionQ4F32Dispatch,
    ) -> Result<Tensor<'rt>> {
        let scratch = self.linear_attention_q4_decode_scratch(weights, dispatch)?;
        let mut commands = self.begin_commands()?;
        self.encode_linear_attention_q4_block_decode_fused_with_scratch_and_state(
            &mut commands,
            LinearAttentionQ4F32DecodeEncodeInputs {
                input,
                output: scratch.block_output(),
                weights,
                recurrent_state,
                conv_history,
                history_len,
                dispatch,
                scratch: &scratch,
            },
        )?;
        commands.commit_and_wait()?;
        Ok(scratch.block_output)
    }

    /// Allocate scratch tensors for repeated single-token Qwen linear-attention decode.
    pub fn linear_attention_q4_decode_scratch<'rt>(
        &'rt self,
        weights: LinearAttentionQ4F32BlockWeights<'_, 'rt>,
        dispatch: LinearAttentionQ4F32Dispatch,
    ) -> Result<LinearAttentionQ4F32DecodeScratch<'rt>> {
        validate_linear_attention_q4_dispatch(dispatch)?;
        validate_linear_attention_q4_projection_shapes(weights, dispatch)?;
        validate_qmv_fast_projection(
            "linear_attention in_proj_qkv",
            weights.in_proj_qkv,
            dispatch.hidden_size,
            dispatch.qkv_features,
        )?;
        validate_qmv_fast_projection(
            "linear_attention in_proj_z",
            weights.in_proj_z,
            dispatch.hidden_size,
            dispatch.value_features,
        )?;
        validate_qmv_fast_projection(
            "linear_attention in_proj_a",
            weights.in_proj_a,
            dispatch.hidden_size,
            dispatch.num_value_heads,
        )?;
        validate_qmv_fast_projection(
            "linear_attention in_proj_b",
            weights.in_proj_b,
            dispatch.hidden_size,
            dispatch.num_value_heads,
        )?;
        validate_qmv_fast_projection(
            "linear_attention out_proj",
            weights.out_proj,
            dispatch.value_features,
            dispatch.hidden_size,
        )?;
        validate_qmv_fast_projection(
            "linear_attention mlp_gate_proj",
            weights.mlp_gate_proj,
            dispatch.hidden_size,
            weights.mlp_gate_proj.out_features(),
        )?;
        validate_qmv_fast_projection(
            "linear_attention mlp_up_proj",
            weights.mlp_up_proj,
            dispatch.hidden_size,
            weights.mlp_gate_proj.out_features(),
        )?;
        validate_qmv_fast_projection(
            "linear_attention mlp_down_proj",
            weights.mlp_down_proj,
            weights.mlp_gate_proj.out_features(),
            dispatch.hidden_size,
        )?;
        let q_rows = dispatch.num_key_heads;
        let v_rows = dispatch.num_value_heads;
        let intermediate_size = weights.mlp_gate_proj.out_features();
        Ok(LinearAttentionQ4F32DecodeScratch {
            attention_input: Tensor::empty_f32(self, [1, dispatch.hidden_size])?,
            qkv: Tensor::empty_f32(self, [1, dispatch.qkv_features])?,
            z: Tensor::empty_f32(self, [1, dispatch.value_features])?,
            a: Tensor::empty_f32(self, [1, dispatch.num_value_heads])?,
            b: Tensor::empty_f32(self, [1, dispatch.num_value_heads])?,
            conv_out: Tensor::empty_f32(self, [1, dispatch.qkv_features])?,
            q_raw: Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?,
            k_raw: Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?,
            v: Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?,
            q: Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?,
            k: Tensor::empty_f32(self, [q_rows, dispatch.key_head_dim])?,
            y: Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?,
            normed: Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?,
            gated_heads: Tensor::empty_f32(self, [v_rows, dispatch.value_head_dim])?,
            attention_residual: Tensor::empty_f32(self, [1, dispatch.hidden_size])?,
            mlp_input: Tensor::empty_f32(self, [1, dispatch.hidden_size])?,
            mlp_gate: Tensor::empty_f32(self, [1, intermediate_size])?,
            mlp_up: Tensor::empty_f32(self, [1, intermediate_size])?,
            mlp_activated: Tensor::empty_f32(self, [1, intermediate_size])?,
            block_output: Tensor::empty_f32(self, [1, dispatch.hidden_size])?,
        })
    }

    /// Encode a single-token Qwen linear-attention decode block into an existing command batch.
    ///
    /// `scratch` and `output` must stay alive until the command batch has completed.
    pub fn encode_linear_attention_q4_block_decode_fused_with_scratch_and_state<'rt>(
        &'rt self,
        commands: &mut CommandBatch<'rt>,
        inputs: LinearAttentionQ4F32DecodeEncodeInputs<'_, 'rt>,
    ) -> Result<()> {
        let LinearAttentionQ4F32DecodeEncodeInputs {
            input,
            output,
            weights,
            recurrent_state,
            conv_history,
            history_len,
            dispatch,
            scratch,
        } = inputs;
        validate_linear_attention_q4_decode_inputs(
            input,
            weights,
            dispatch,
            recurrent_state,
            conv_history,
            history_len,
        )?;
        validate_one_token_output_tensor(
            output,
            dispatch.hidden_size,
            "linear_attention decode output",
        )?;
        validate_linear_attention_q4_decode_scratch(scratch, weights, dispatch)?;
        let q_rows = dispatch.num_key_heads;
        let v_rows = dispatch.num_value_heads;
        let intermediate_size = weights.mlp_gate_proj.out_features();

        commands.encode_rms_norm_f32(
            input.metal_buffer(),
            weights.input_layernorm_weight.metal_buffer(),
            scratch.attention_input.metal_buffer(),
            1,
            dispatch.hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.attention_input,
            weights.in_proj_qkv,
            &scratch.qkv,
            1,
            dispatch.hidden_size,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.attention_input,
            weights.in_proj_z,
            &scratch.z,
            1,
            dispatch.hidden_size,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.attention_input,
            weights.in_proj_a,
            &scratch.a,
            1,
            dispatch.hidden_size,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.attention_input,
            weights.in_proj_b,
            &scratch.b,
            1,
            dispatch.hidden_size,
        )?;
        commands.encode_linear_attention_decode_conv1d_silu_f32(
            scratch.qkv.metal_buffer(),
            conv_history.metal_buffer(),
            weights.conv1d_weight.metal_buffer(),
            scratch.conv_out.metal_buffer(),
            LinearAttentionDecodeConv1dF32Dispatch {
                channels: dispatch.qkv_features,
                kernel_dim: dispatch.conv_kernel_dim,
                history_len,
            },
        )?;
        commands.encode_split_qkv_f32(
            scratch.conv_out.metal_buffer(),
            scratch.q_raw.metal_buffer(),
            scratch.k_raw.metal_buffer(),
            scratch.v.metal_buffer(),
            SplitQkvF32Dispatch {
                seq_len: 1,
                num_key_heads: dispatch.num_key_heads,
                num_value_heads: dispatch.num_value_heads,
                key_head_dim: dispatch.key_head_dim,
                value_head_dim: dispatch.value_head_dim,
            },
        )?;
        commands.encode_rms_norm_f32(
            scratch.q_raw.metal_buffer(),
            weights.q_norm_weight.metal_buffer(),
            scratch.q.metal_buffer(),
            q_rows,
            dispatch.key_head_dim,
            1.0e-6,
        )?;
        commands.encode_rms_norm_f32(
            scratch.k_raw.metal_buffer(),
            weights.k_norm_weight.metal_buffer(),
            scratch.k.metal_buffer(),
            q_rows,
            dispatch.key_head_dim,
            1.0e-6,
        )?;
        commands.encode_gated_delta_step_f32(
            GatedDeltaStepF32Buffers {
                q: scratch.q.metal_buffer(),
                k: scratch.k.metal_buffer(),
                v: scratch.v.metal_buffer(),
                a: scratch.a.metal_buffer(),
                b: scratch.b.metal_buffer(),
                a_log: weights.a_log.metal_buffer(),
                dt_bias: weights.dt_bias.metal_buffer(),
                state: recurrent_state.metal_buffer(),
                output: scratch.y.metal_buffer(),
            },
            GatedDeltaStepF32Dispatch {
                num_key_heads: dispatch.num_key_heads,
                num_value_heads: dispatch.num_value_heads,
                key_head_dim: dispatch.key_head_dim,
                value_head_dim: dispatch.value_head_dim,
            },
        )?;
        commands.encode_rms_norm_f32(
            scratch.y.metal_buffer(),
            weights.linear_attn_norm_weight.metal_buffer(),
            scratch.normed.metal_buffer(),
            v_rows,
            dispatch.value_head_dim,
            dispatch.rms_norm_epsilon,
        )?;
        commands.encode_silu_mul_f32(
            scratch.z.metal_buffer(),
            scratch.normed.metal_buffer(),
            scratch.gated_heads.metal_buffer(),
            scratch.gated_heads.element_count(),
        )?;
        encode_linear_q4_f32_qmv_fast_residual_checked(
            commands,
            &scratch.gated_heads,
            weights.out_proj,
            input,
            &scratch.attention_residual,
            1,
            dispatch.value_features,
        )?;
        commands.encode_rms_norm_f32(
            scratch.attention_residual.metal_buffer(),
            weights.post_attention_layernorm_weight.metal_buffer(),
            scratch.mlp_input.metal_buffer(),
            1,
            dispatch.hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.mlp_input,
            weights.mlp_gate_proj,
            &scratch.mlp_gate,
            1,
            dispatch.hidden_size,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.mlp_input,
            weights.mlp_up_proj,
            &scratch.mlp_up,
            1,
            dispatch.hidden_size,
        )?;
        commands.encode_silu_mul_f32(
            scratch.mlp_gate.metal_buffer(),
            scratch.mlp_up.metal_buffer(),
            scratch.mlp_activated.metal_buffer(),
            scratch.mlp_activated.element_count(),
        )?;
        encode_linear_q4_f32_qmv_fast_residual_checked(
            commands,
            &scratch.mlp_activated,
            weights.mlp_down_proj,
            &scratch.attention_residual,
            output,
            1,
            intermediate_size,
        )?;
        Ok(())
    }

    /// Run a Qwen full-attention residual path in one Metal command batch.
    pub fn full_attention_q4_residual_fused<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: FullAttentionQ4F32CoreWeights<'_, 'rt>,
        dispatch: FullAttentionQ4F32Dispatch,
    ) -> Result<Tensor<'rt>> {
        let mut commands = self.begin_commands()?;
        let output =
            self.encode_full_attention_q4_residual(&mut commands, input, weights, dispatch)?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Decode one token through a complete Qwen full-attention block and update KV cache.
    pub fn full_attention_q4_block_decode_fused_with_cache<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: FullAttentionQ4F32BlockWeights<'_, 'rt>,
        cache: &mut MetalF32KvCache<'rt>,
        dispatch: FullAttentionQ4F32Dispatch,
    ) -> Result<Tensor<'rt>> {
        let scratch = self.full_attention_q4_decode_scratch(input, weights, dispatch)?;
        let output = Tensor::empty_f32(self, input.shape().clone())?;
        let mut commands = self.begin_commands()?;
        self.encode_full_attention_q4_block_decode_fused_with_scratch_and_cache(
            &mut commands,
            FullAttentionQ4F32DecodeEncodeInputs {
                input,
                output: &output,
                weights,
                cache,
                dispatch,
                scratch: &scratch,
            },
        )?;
        commands.commit_and_wait()?;
        cache.mark_appended(1);
        Ok(output)
    }

    /// Allocate scratch tensors for repeated single-token Qwen full-attention decode.
    pub fn full_attention_q4_decode_scratch<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: FullAttentionQ4F32BlockWeights<'_, 'rt>,
        dispatch: FullAttentionQ4F32Dispatch,
    ) -> Result<FullAttentionQ4F32DecodeScratch<'rt>> {
        validate_full_attention_q4_decode_block_inputs(input, weights, dispatch)?;
        let hidden_size = input.shape().dims()[1];
        let intermediate_size = weights.mlp_gate_proj.out_features();
        let q_rows = dispatch.num_attention_heads;
        let kv_rows = dispatch.num_key_value_heads;
        Ok(FullAttentionQ4F32DecodeScratch {
            attention_input: Tensor::empty_f32(self, [1, hidden_size])?,
            q_and_gate: Tensor::empty_f32(self, [1, weights.core.q_proj.out_features()])?,
            k_raw_flat: Tensor::empty_f32(self, [kv_rows, dispatch.head_dim])?,
            v_flat: Tensor::empty_f32(self, [kv_rows, dispatch.head_dim])?,
            q_raw: Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?,
            q_gate: Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?,
            q_rope: Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?,
            k_rope: Tensor::empty_f32(self, [kv_rows, dispatch.head_dim])?,
            context: Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?,
            gated_context: Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?,
            attention_residual: Tensor::empty_f32(self, [1, hidden_size])?,
            mlp_input: Tensor::empty_f32(self, [1, hidden_size])?,
            mlp_gate: Tensor::empty_f32(self, [1, intermediate_size])?,
            mlp_up: Tensor::empty_f32(self, [1, intermediate_size])?,
            mlp_activated: Tensor::empty_f32(self, [1, intermediate_size])?,
            block_output: Tensor::empty_f32(self, [1, hidden_size])?,
        })
    }

    /// Encode one full-attention decode block into an existing command batch.
    ///
    /// `scratch`, `output`, and the cache buffers must stay alive until the batch completes.
    pub fn encode_full_attention_q4_block_decode_fused_with_scratch_and_cache<'rt>(
        &'rt self,
        commands: &mut CommandBatch<'rt>,
        inputs: FullAttentionQ4F32DecodeEncodeInputs<'_, 'rt>,
    ) -> Result<()> {
        let FullAttentionQ4F32DecodeEncodeInputs {
            input,
            output,
            weights,
            cache,
            dispatch,
            scratch,
        } = inputs;
        validate_full_attention_q4_decode_inputs(input, weights, cache, dispatch)?;
        validate_one_token_output_tensor(
            output,
            input.shape().dims()[1],
            "full_attention decode output",
        )?;
        validate_full_attention_q4_decode_scratch(input, scratch, weights, dispatch)?;
        let old_seq_len = cache.seq_len();
        let next_seq_len = old_seq_len
            .checked_add(1)
            .ok_or_else(|| RuntimeError::new("full_attention decode cache seq_len overflow"))?;
        let dst_element_offset = cache.append_destination_element_offset(1)?;
        let hidden_size = input.shape().dims()[1];
        let intermediate_size = weights.mlp_gate_proj.out_features();
        let values_per_token = cache.values_per_token();
        commands.encode_rms_norm_f32(
            input.metal_buffer(),
            weights.core.input_layernorm_weight.metal_buffer(),
            scratch.attention_input.metal_buffer(),
            1,
            hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.attention_input,
            weights.core.q_proj,
            &scratch.q_and_gate,
            1,
            hidden_size,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.attention_input,
            weights.core.k_proj,
            &scratch.k_raw_flat,
            1,
            hidden_size,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.attention_input,
            weights.core.v_proj,
            &scratch.v_flat,
            1,
            hidden_size,
        )?;
        commands.encode_split_q_gate_f32(
            scratch.q_and_gate.metal_buffer(),
            scratch.q_raw.metal_buffer(),
            scratch.q_gate.metal_buffer(),
            SplitQGateF32Dispatch {
                batch_size: 1,
                num_heads: dispatch.num_attention_heads,
                head_dim: dispatch.head_dim,
            },
        )?;
        commands.encode_qk_rms_norm_rope_f32(
            QkRmsNormRopeF32Buffers {
                q_input: scratch.q_raw.metal_buffer(),
                k_input: scratch.k_raw_flat.metal_buffer(),
                q_weight: weights.core.q_norm_weight.metal_buffer(),
                k_weight: weights.core.k_norm_weight.metal_buffer(),
                q_output: scratch.q_rope.metal_buffer(),
                k_output: scratch.k_rope.metal_buffer(),
            },
            QkRmsNormRopeF32Dispatch {
                seq_len: 1,
                num_attention_heads: dispatch.num_attention_heads,
                num_key_value_heads: dispatch.num_key_value_heads,
                head_dim: dispatch.head_dim,
                rotary_dim: dispatch.rotary_dim,
                theta: dispatch.rope_theta,
                epsilon: dispatch.rms_norm_epsilon,
            },
            old_seq_len,
        )?;
        commands.encode_copy_f32(
            scratch.k_rope.metal_buffer(),
            cache.k_buffer(),
            0,
            dst_element_offset,
            values_per_token,
        )?;
        commands.encode_copy_f32(
            scratch.v_flat.metal_buffer(),
            cache.v_buffer(),
            0,
            dst_element_offset,
            values_per_token,
        )?;
        commands.encode_decode_attention_f32(
            scratch.q_rope.metal_buffer(),
            cache.k_buffer(),
            cache.v_buffer(),
            scratch.context.metal_buffer(),
            DecodeAttentionF32Dispatch {
                kv_len: next_seq_len,
                num_heads: dispatch.num_attention_heads,
                num_kv_heads: dispatch.num_key_value_heads,
                head_dim: dispatch.head_dim,
            },
        )?;
        commands.encode_sigmoid_mul_f32(
            scratch.q_gate.metal_buffer(),
            scratch.context.metal_buffer(),
            scratch.gated_context.metal_buffer(),
            scratch.gated_context.element_count(),
        )?;
        encode_linear_q4_f32_qmv_fast_residual_checked(
            commands,
            &scratch.gated_context,
            weights.core.o_proj,
            input,
            &scratch.attention_residual,
            1,
            weights.core.o_proj.in_features(),
        )?;
        commands.encode_rms_norm_f32(
            scratch.attention_residual.metal_buffer(),
            weights.post_attention_layernorm_weight.metal_buffer(),
            scratch.mlp_input.metal_buffer(),
            1,
            hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.mlp_input,
            weights.mlp_gate_proj,
            &scratch.mlp_gate,
            1,
            hidden_size,
        )?;
        encode_linear_q4_f32_qmv_fast_checked(
            commands,
            &scratch.mlp_input,
            weights.mlp_up_proj,
            &scratch.mlp_up,
            1,
            hidden_size,
        )?;
        commands.encode_silu_mul_f32(
            scratch.mlp_gate.metal_buffer(),
            scratch.mlp_up.metal_buffer(),
            scratch.mlp_activated.metal_buffer(),
            scratch.mlp_activated.element_count(),
        )?;
        encode_linear_q4_f32_qmv_fast_residual_checked(
            commands,
            &scratch.mlp_activated,
            weights.mlp_down_proj,
            &scratch.attention_residual,
            output,
            1,
            intermediate_size,
        )?;
        Ok(())
    }

    /// Allocate scratch tensors for repeated Qwen full-attention q4 block execution.
    pub fn full_attention_q4_scratch<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: FullAttentionQ4F32BlockWeights<'_, 'rt>,
        dispatch: FullAttentionQ4F32Dispatch,
    ) -> Result<FullAttentionQ4F32Scratch<'rt>> {
        validate_full_attention_q4_block_inputs(input, weights, dispatch)?;
        let input_dims = input.shape().dims();
        let seq_len = input_dims[0];
        let hidden_size = input_dims[1];
        let q_rows = seq_len
            .checked_mul(dispatch.num_attention_heads)
            .ok_or_else(|| RuntimeError::new("full_attention scratch q row count overflow"))?;
        let kv_rows = seq_len
            .checked_mul(dispatch.num_key_value_heads)
            .ok_or_else(|| RuntimeError::new("full_attention scratch kv row count overflow"))?;
        let intermediate_size = weights.mlp_gate_proj.out_features();
        let hidden_elements = seq_len
            .checked_mul(hidden_size)
            .ok_or_else(|| RuntimeError::new("full_attention scratch hidden element overflow"))?;
        let attention_elements = q_rows.checked_mul(dispatch.head_dim).ok_or_else(|| {
            RuntimeError::new("full_attention scratch attention element overflow")
        })?;
        let kv_attention_elements = kv_rows.checked_mul(dispatch.head_dim).ok_or_else(|| {
            RuntimeError::new("full_attention scratch kv attention element overflow")
        })?;
        let intermediate_elements = seq_len.checked_mul(intermediate_size).ok_or_else(|| {
            RuntimeError::new("full_attention scratch intermediate element overflow")
        })?;
        let qkv_features = weights
            .core
            .q_proj
            .out_features()
            .checked_add(weights.core.k_proj.out_features())
            .and_then(|value| value.checked_add(weights.core.v_proj.out_features()))
            .ok_or_else(|| RuntimeError::new("full_attention scratch qkv feature overflow"))?;
        let gate_up_features = intermediate_size
            .checked_mul(2)
            .ok_or_else(|| RuntimeError::new("full_attention scratch gate/up feature overflow"))?;
        let allocate_mlp_fallback = weights.mlp_gate_up_proj.is_none() || seq_len < 64;
        Ok(FullAttentionQ4F32Scratch {
            attention_input: Tensor::empty_f32(self, [seq_len, hidden_size])?,
            attention_input_f16: self.alloc_buffer(f16_byte_len(
                hidden_elements,
                "full_attention attention_input f16",
            )?)?,
            qkv_concat: Tensor::empty_f32(self, [seq_len, qkv_features])?,
            q_and_gate: Tensor::empty_f32(self, [seq_len, weights.core.q_proj.out_features()])?,
            k_raw_flat: Tensor::empty_f32(self, [kv_rows, dispatch.head_dim])?,
            v_flat: Tensor::empty_f32(self, [kv_rows, dispatch.head_dim])?,
            q_raw: Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?,
            q_gate: Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?,
            q_rope: Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?,
            k_rope: Tensor::empty_f32(self, [kv_rows, dispatch.head_dim])?,
            q_rope_f16: self.alloc_buffer(f16_byte_len(
                attention_elements,
                "full_attention q_rope f16",
            )?)?,
            k_rope_f16: self.alloc_buffer(f16_byte_len(
                kv_attention_elements,
                "full_attention k_rope f16",
            )?)?,
            v_flat_f16: self.alloc_buffer(f16_byte_len(
                kv_attention_elements,
                "full_attention v_flat f16",
            )?)?,
            context: Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?,
            gated_context: Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?,
            gated_context_f16: self.alloc_buffer(f16_byte_len(
                attention_elements,
                "full_attention gated_context f16",
            )?)?,
            attention_residual: Tensor::empty_f32(self, [seq_len, hidden_size])?,
            mlp_input: Tensor::empty_f32(self, [seq_len, hidden_size])?,
            mlp_input_f16: self.alloc_buffer(f16_byte_len(
                hidden_elements,
                "full_attention mlp_input f16",
            )?)?,
            mlp_gate_up: Tensor::empty_f32(self, [seq_len, gate_up_features])?,
            mlp_gate: if allocate_mlp_fallback {
                Some(Tensor::empty_f32(self, [seq_len, intermediate_size])?)
            } else {
                None
            },
            mlp_up: if allocate_mlp_fallback {
                Some(Tensor::empty_f32(self, [seq_len, intermediate_size])?)
            } else {
                None
            },
            mlp_activated: Tensor::empty_f32(self, [seq_len, intermediate_size])?,
            mlp_activated_f16: self.alloc_buffer(f16_byte_len(
                intermediate_elements,
                "full_attention mlp_activated f16",
            )?)?,
            block_output: Tensor::empty_f32(self, [seq_len, hidden_size])?,
        })
    }

    /// Run a Qwen full-attention residual path using preallocated scratch tensors.
    pub fn full_attention_q4_residual_fused_with_scratch<'scratch, 'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: FullAttentionQ4F32CoreWeights<'_, 'rt>,
        dispatch: FullAttentionQ4F32Dispatch,
        scratch: &'scratch FullAttentionQ4F32Scratch<'rt>,
    ) -> Result<&'scratch Tensor<'rt>> {
        validate_full_attention_q4_core_inputs(input, weights, dispatch)?;
        validate_full_attention_q4_scratch(input, scratch, dispatch, None)?;
        let mut commands = self.begin_commands()?;
        self.encode_full_attention_q4_residual_into(
            &mut commands,
            input,
            weights,
            dispatch,
            scratch,
        )?;
        commands.commit_and_wait()?;
        Ok(scratch.attention_residual())
    }

    /// Run a complete Qwen full-attention transformer block in one Metal command batch.
    pub fn full_attention_q4_block_fused<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: FullAttentionQ4F32BlockWeights<'_, 'rt>,
        dispatch: FullAttentionQ4F32Dispatch,
    ) -> Result<Tensor<'rt>> {
        validate_full_attention_q4_block_inputs(input, weights, dispatch)?;
        let mut commands = self.begin_commands()?;
        let attention_residual =
            self.encode_full_attention_q4_residual(&mut commands, input, weights.core, dispatch)?;
        let input_dims = input.shape().dims();
        let batch_size = input_dims[0];
        let hidden_size = input_dims[1];
        let intermediate_size = weights.mlp_gate_proj.out_features();
        let mlp_input = Tensor::empty_f32(self, [batch_size, hidden_size])?;
        let mlp_gate = Tensor::empty_f32(self, [batch_size, intermediate_size])?;
        let mlp_up = Tensor::empty_f32(self, [batch_size, intermediate_size])?;
        let activated = Tensor::empty_f32(self, [batch_size, intermediate_size])?;
        let output = Tensor::empty_f32(self, [batch_size, hidden_size])?;

        commands.encode_rms_norm_f32(
            attention_residual.metal_buffer(),
            weights.post_attention_layernorm_weight.metal_buffer(),
            mlp_input.metal_buffer(),
            batch_size,
            hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        let gate_dispatch = LinearQ4F32Dispatch {
            batch_size,
            in_features: hidden_size,
            out_features: weights.mlp_gate_proj.out_features(),
            group_size: weights.mlp_gate_proj.group_size(),
            groups_per_row: weights.mlp_gate_proj.groups_per_row(),
        };
        encode_linear_q4_f32_auto(
            &mut commands,
            mlp_input.metal_buffer(),
            weights.mlp_gate_proj,
            None,
            mlp_gate.metal_buffer(),
            gate_dispatch,
        )?;
        encode_linear_q4_f32_auto(
            &mut commands,
            mlp_input.metal_buffer(),
            weights.mlp_up_proj,
            None,
            mlp_up.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features: hidden_size,
                out_features: weights.mlp_up_proj.out_features(),
                group_size: weights.mlp_up_proj.group_size(),
                groups_per_row: weights.mlp_up_proj.groups_per_row(),
            },
        )?;
        commands.encode_silu_mul_f32(
            mlp_gate.metal_buffer(),
            mlp_up.metal_buffer(),
            activated.metal_buffer(),
            activated.element_count(),
        )?;
        encode_linear_q4_f32_auto_residual(
            &mut commands,
            activated.metal_buffer(),
            weights.mlp_down_proj,
            attention_residual.metal_buffer(),
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size,
                in_features: intermediate_size,
                out_features: hidden_size,
                group_size: weights.mlp_down_proj.group_size(),
                groups_per_row: weights.mlp_down_proj.groups_per_row(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Run a complete Qwen full-attention block using preallocated scratch tensors.
    pub fn full_attention_q4_block_fused_with_scratch<'scratch, 'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: FullAttentionQ4F32BlockWeights<'_, 'rt>,
        dispatch: FullAttentionQ4F32Dispatch,
        scratch: &'scratch FullAttentionQ4F32Scratch<'rt>,
    ) -> Result<&'scratch Tensor<'rt>> {
        validate_full_attention_q4_block_inputs(input, weights, dispatch)?;
        validate_full_attention_q4_scratch(
            input,
            scratch,
            dispatch,
            Some(weights.mlp_gate_proj.out_features()),
        )?;
        let mut commands = self.begin_commands()?;
        self.encode_full_attention_q4_residual_into(
            &mut commands,
            input,
            weights.core,
            dispatch,
            scratch,
        )?;
        let input_dims = input.shape().dims();
        let batch_size = input_dims[0];
        let hidden_size = input_dims[1];
        let intermediate_size = weights.mlp_gate_proj.out_features();
        let hidden_elements = batch_size
            .checked_mul(hidden_size)
            .ok_or_else(|| RuntimeError::new("full_attention mlp hidden element overflow"))?;
        let intermediate_elements = batch_size
            .checked_mul(intermediate_size)
            .ok_or_else(|| RuntimeError::new("full_attention mlp intermediate element overflow"))?;
        commands.encode_rms_norm_f32(
            scratch.attention_residual.metal_buffer(),
            weights.post_attention_layernorm_weight.metal_buffer(),
            scratch.mlp_input.metal_buffer(),
            batch_size,
            hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        if let Some(gate_up_proj) = weights.mlp_gate_up_proj.filter(|_| batch_size >= 64) {
            commands.encode_f32_to_f16(
                scratch.mlp_input.metal_buffer(),
                &scratch.mlp_input_f16,
                hidden_elements,
            )?;
            commands.encode_linear_f16_input_mps_f32(
                &scratch.mlp_input_f16,
                gate_up_proj,
                scratch.mlp_gate_up.metal_buffer(),
                LinearF16F32Dispatch {
                    batch_size,
                    in_features: hidden_size,
                    out_features: gate_up_proj.out_features(),
                },
            )?;
            commands.encode_silu_mul_split_f32(
                scratch.mlp_gate_up.metal_buffer(),
                scratch.mlp_activated.metal_buffer(),
                SiluMulSplitF32Dispatch {
                    batch_size,
                    features: intermediate_size,
                },
            )?;
        } else {
            let mlp_gate = scratch.mlp_gate.as_ref().ok_or_else(|| {
                RuntimeError::new("full_attention scratch mlp_gate fallback buffer is missing")
            })?;
            let mlp_up = scratch.mlp_up.as_ref().ok_or_else(|| {
                RuntimeError::new("full_attention scratch mlp_up fallback buffer is missing")
            })?;
            encode_linear_q4_f32_auto(
                &mut commands,
                scratch.mlp_input.metal_buffer(),
                weights.mlp_gate_proj,
                None,
                mlp_gate.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size,
                    in_features: hidden_size,
                    out_features: weights.mlp_gate_proj.out_features(),
                    group_size: weights.mlp_gate_proj.group_size(),
                    groups_per_row: weights.mlp_gate_proj.groups_per_row(),
                },
            )?;
            encode_linear_q4_f32_auto(
                &mut commands,
                scratch.mlp_input.metal_buffer(),
                weights.mlp_up_proj,
                None,
                mlp_up.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size,
                    in_features: hidden_size,
                    out_features: weights.mlp_up_proj.out_features(),
                    group_size: weights.mlp_up_proj.group_size(),
                    groups_per_row: weights.mlp_up_proj.groups_per_row(),
                },
            )?;
            commands.encode_silu_mul_f32(
                mlp_gate.metal_buffer(),
                mlp_up.metal_buffer(),
                scratch.mlp_activated.metal_buffer(),
                scratch.mlp_activated.element_count(),
            )?;
        }
        if batch_size >= 64 && weights.mlp_down_proj.has_f16_values() {
            commands.encode_f32_to_f16(
                scratch.mlp_activated.metal_buffer(),
                &scratch.mlp_activated_f16,
                intermediate_elements,
            )?;
            commands.encode_linear_q4_f16_input_mps_f32(
                &scratch.mlp_activated_f16,
                weights.mlp_down_proj,
                scratch.block_output.metal_buffer(),
                LinearF16F32Dispatch {
                    batch_size,
                    in_features: intermediate_size,
                    out_features: hidden_size,
                },
            )?;
            commands.encode_add_f32(
                scratch.block_output.metal_buffer(),
                scratch.attention_residual.metal_buffer(),
                scratch.block_output.metal_buffer(),
                hidden_elements,
            )?;
        } else {
            encode_linear_q4_f32_auto_residual(
                &mut commands,
                scratch.mlp_activated.metal_buffer(),
                weights.mlp_down_proj,
                scratch.attention_residual.metal_buffer(),
                scratch.block_output.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size,
                    in_features: intermediate_size,
                    out_features: hidden_size,
                    group_size: weights.mlp_down_proj.group_size(),
                    groups_per_row: weights.mlp_down_proj.groups_per_row(),
                },
            )?;
        }
        commands.commit_and_wait()?;
        Ok(scratch.block_output())
    }

    /// Run a full-attention prefill block using scratch and update KV cache in the same batch.
    pub fn full_attention_q4_block_prefill_fused_with_scratch_and_cache<'rt>(
        &'rt self,
        input: &Tensor<'rt>,
        weights: FullAttentionQ4F32BlockWeights<'_, 'rt>,
        cache: &mut MetalF32KvCache<'rt>,
        dispatch: FullAttentionQ4F32Dispatch,
        scratch: &FullAttentionQ4F32Scratch<'rt>,
    ) -> Result<Tensor<'rt>> {
        validate_full_attention_q4_block_inputs(input, weights, dispatch)?;
        validate_full_attention_q4_scratch(
            input,
            scratch,
            dispatch,
            Some(weights.mlp_gate_proj.out_features()),
        )?;
        if cache.num_kv_heads() != dispatch.num_key_value_heads
            || cache.head_dim() != dispatch.head_dim
        {
            return Err(RuntimeError::new(format!(
                "full_attention prefill cache shape [kv_heads={}, head_dim={}] does not match dispatch [kv_heads={}, head_dim={}]",
                cache.num_kv_heads(),
                cache.head_dim(),
                dispatch.num_key_value_heads,
                dispatch.head_dim
            ))
            .into());
        }
        let input_dims = input.shape().dims();
        let seq_len = input_dims[0];
        let hidden_size = input_dims[1];
        let output = Tensor::empty_f32(self, [seq_len, hidden_size])?;

        let mut commands = self.begin_commands()?;
        self.encode_full_attention_q4_block_prefill_fused_with_scratch_and_cache(
            &mut commands,
            FullAttentionQ4F32PrefillEncodeInputs {
                input,
                output: &output,
                weights,
                cache,
                dispatch,
                scratch,
            },
        )?;
        commands.commit_and_wait()?;
        cache.mark_appended(seq_len);
        Ok(output)
    }

    /// Encode a full-attention prefill block into an existing command batch.
    pub fn encode_full_attention_q4_block_prefill_fused_with_scratch_and_cache<'rt>(
        &'rt self,
        commands: &mut CommandBatch<'rt>,
        inputs: FullAttentionQ4F32PrefillEncodeInputs<'_, 'rt>,
    ) -> Result<()> {
        let FullAttentionQ4F32PrefillEncodeInputs {
            input,
            output,
            weights,
            cache,
            dispatch,
            scratch,
        } = inputs;
        validate_full_attention_q4_block_inputs(input, weights, dispatch)?;
        validate_full_attention_q4_scratch(
            input,
            scratch,
            dispatch,
            Some(weights.mlp_gate_proj.out_features()),
        )?;
        if cache.num_kv_heads() != dispatch.num_key_value_heads
            || cache.head_dim() != dispatch.head_dim
        {
            return Err(RuntimeError::new(format!(
                "full_attention prefill cache shape [kv_heads={}, head_dim={}] does not match dispatch [kv_heads={}, head_dim={}]",
                cache.num_kv_heads(),
                cache.head_dim(),
                dispatch.num_key_value_heads,
                dispatch.head_dim
            ))
            .into());
        }
        let input_dims = input.shape().dims();
        let seq_len = input_dims[0];
        let hidden_size = input_dims[1];
        if output.shape().dims() != [seq_len, hidden_size] {
            return Err(RuntimeError::new(format!(
                "full_attention prefill output shape {:?} does not match expected [{seq_len}, {hidden_size}]",
                output.shape().dims()
            ))
            .into());
        }
        let dst_element_offset = cache.append_destination_element_offset(seq_len)?;
        let cache_element_count = seq_len
            .checked_mul(cache.values_per_token())
            .ok_or_else(|| RuntimeError::new("full_attention prefill cache copy count overflow"))?;
        self.encode_full_attention_q4_residual_into(
            commands,
            input,
            weights.core,
            dispatch,
            scratch,
        )?;
        let intermediate_size = weights.mlp_gate_proj.out_features();
        let hidden_elements = seq_len
            .checked_mul(hidden_size)
            .ok_or_else(|| RuntimeError::new("full_attention prefill hidden element overflow"))?;
        let intermediate_elements = seq_len.checked_mul(intermediate_size).ok_or_else(|| {
            RuntimeError::new("full_attention prefill intermediate element overflow")
        })?;
        commands.encode_rms_norm_f32(
            scratch.attention_residual.metal_buffer(),
            weights.post_attention_layernorm_weight.metal_buffer(),
            scratch.mlp_input.metal_buffer(),
            seq_len,
            hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        if let Some(gate_up_proj) = weights.mlp_gate_up_proj.filter(|_| seq_len >= 64) {
            commands.encode_f32_to_f16(
                scratch.mlp_input.metal_buffer(),
                &scratch.mlp_input_f16,
                hidden_elements,
            )?;
            commands.encode_linear_f16_input_mps_f32(
                &scratch.mlp_input_f16,
                gate_up_proj,
                scratch.mlp_gate_up.metal_buffer(),
                LinearF16F32Dispatch {
                    batch_size: seq_len,
                    in_features: hidden_size,
                    out_features: gate_up_proj.out_features(),
                },
            )?;
            commands.encode_silu_mul_split_f32(
                scratch.mlp_gate_up.metal_buffer(),
                scratch.mlp_activated.metal_buffer(),
                SiluMulSplitF32Dispatch {
                    batch_size: seq_len,
                    features: intermediate_size,
                },
            )?;
        } else {
            let mlp_gate = scratch.mlp_gate.as_ref().ok_or_else(|| {
                RuntimeError::new("full_attention scratch mlp_gate fallback buffer is missing")
            })?;
            let mlp_up = scratch.mlp_up.as_ref().ok_or_else(|| {
                RuntimeError::new("full_attention scratch mlp_up fallback buffer is missing")
            })?;
            encode_linear_q4_f32_auto(
                commands,
                scratch.mlp_input.metal_buffer(),
                weights.mlp_gate_proj,
                None,
                mlp_gate.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: hidden_size,
                    out_features: weights.mlp_gate_proj.out_features(),
                    group_size: weights.mlp_gate_proj.group_size(),
                    groups_per_row: weights.mlp_gate_proj.groups_per_row(),
                },
            )?;
            encode_linear_q4_f32_auto(
                commands,
                scratch.mlp_input.metal_buffer(),
                weights.mlp_up_proj,
                None,
                mlp_up.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: hidden_size,
                    out_features: weights.mlp_up_proj.out_features(),
                    group_size: weights.mlp_up_proj.group_size(),
                    groups_per_row: weights.mlp_up_proj.groups_per_row(),
                },
            )?;
            commands.encode_silu_mul_f32(
                mlp_gate.metal_buffer(),
                mlp_up.metal_buffer(),
                scratch.mlp_activated.metal_buffer(),
                scratch.mlp_activated.element_count(),
            )?;
        }
        if seq_len >= 64 && weights.mlp_down_proj.has_f16_values() {
            commands.encode_f32_to_f16(
                scratch.mlp_activated.metal_buffer(),
                &scratch.mlp_activated_f16,
                intermediate_elements,
            )?;
            commands.encode_linear_q4_f16_input_mps_f32(
                &scratch.mlp_activated_f16,
                weights.mlp_down_proj,
                output.metal_buffer(),
                LinearF16F32Dispatch {
                    batch_size: seq_len,
                    in_features: intermediate_size,
                    out_features: hidden_size,
                },
            )?;
            commands.encode_add_f32(
                output.metal_buffer(),
                scratch.attention_residual.metal_buffer(),
                output.metal_buffer(),
                hidden_elements,
            )?;
        } else {
            encode_linear_q4_f32_auto_residual(
                commands,
                scratch.mlp_activated.metal_buffer(),
                weights.mlp_down_proj,
                scratch.attention_residual.metal_buffer(),
                output.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: intermediate_size,
                    out_features: hidden_size,
                    group_size: weights.mlp_down_proj.group_size(),
                    groups_per_row: weights.mlp_down_proj.groups_per_row(),
                },
            )?;
        }
        commands.encode_copy_f32(
            scratch.key().metal_buffer(),
            cache.k_buffer(),
            0,
            dst_element_offset,
            cache_element_count,
        )?;
        commands.encode_copy_f32(
            scratch.value().metal_buffer(),
            cache.v_buffer(),
            0,
            dst_element_offset,
            cache_element_count,
        )?;
        Ok(())
    }

    /// Profile a Qwen full-attention prefill block using preallocated scratch tensors.
    ///
    /// This method intentionally commits after each logical stage so the timings
    /// are useful for bottleneck attribution rather than throughput measurement.
    pub fn profile_full_attention_q4_block_prefill_fused_with_scratch_and_cache<'rt>(
        &'rt self,
        inputs: FullAttentionQ4F32PrefillEncodeInputs<'_, 'rt>,
    ) -> Result<FullAttentionQ4F32PrefillProfile> {
        let FullAttentionQ4F32PrefillEncodeInputs {
            input,
            output,
            weights,
            cache,
            dispatch,
            scratch,
        } = inputs;
        validate_full_attention_q4_block_inputs(input, weights, dispatch)?;
        validate_full_attention_q4_scratch(
            input,
            scratch,
            dispatch,
            Some(weights.mlp_gate_proj.out_features()),
        )?;
        if cache.num_kv_heads() != dispatch.num_key_value_heads
            || cache.head_dim() != dispatch.head_dim
        {
            return Err(RuntimeError::new(format!(
                "full_attention profile cache shape [kv_heads={}, head_dim={}] does not match dispatch [kv_heads={}, head_dim={}]",
                cache.num_kv_heads(),
                cache.head_dim(),
                dispatch.num_key_value_heads,
                dispatch.head_dim
            ))
            .into());
        }
        let input_dims = input.shape().dims();
        let seq_len = input_dims[0];
        let hidden_size = input_dims[1];
        if output.shape().dims() != [seq_len, hidden_size] {
            return Err(RuntimeError::new(format!(
                "full_attention profile output shape {:?} does not match expected [{seq_len}, {hidden_size}]",
                output.shape().dims()
            ))
            .into());
        }
        let hidden_elements = seq_len
            .checked_mul(hidden_size)
            .ok_or_else(|| RuntimeError::new("full_attention profile hidden element overflow"))?;
        let attention_features = weights.core.o_proj.in_features();
        let attention_elements = seq_len.checked_mul(attention_features).ok_or_else(|| {
            RuntimeError::new("full_attention profile attention element overflow")
        })?;
        let kv_attention_elements = seq_len
            .checked_mul(dispatch.num_key_value_heads)
            .and_then(|value| value.checked_mul(dispatch.head_dim))
            .ok_or_else(|| {
                RuntimeError::new("full_attention profile kv attention element overflow")
            })?;
        let intermediate_size = weights.mlp_gate_proj.out_features();
        let intermediate_elements = seq_len.checked_mul(intermediate_size).ok_or_else(|| {
            RuntimeError::new("full_attention profile intermediate element overflow")
        })?;
        let cache_element_count = seq_len
            .checked_mul(cache.values_per_token())
            .ok_or_else(|| RuntimeError::new("full_attention profile cache copy count overflow"))?;
        let dst_element_offset = cache.append_destination_element_offset(seq_len)?;
        let attention_dispatch = CausalAttentionF32Dispatch {
            seq_len,
            num_heads: dispatch.num_attention_heads,
            num_kv_heads: dispatch.num_key_value_heads,
            head_dim: dispatch.head_dim,
        };
        let qk_dispatch = QkRmsNormRopeF32Dispatch {
            seq_len,
            num_attention_heads: dispatch.num_attention_heads,
            num_key_value_heads: dispatch.num_key_value_heads,
            head_dim: dispatch.head_dim,
            rotary_dim: dispatch.rotary_dim,
            theta: dispatch.rope_theta,
            epsilon: dispatch.rms_norm_epsilon,
        };
        let use_f16_attention = seq_len >= 64;
        let use_flash_attention = use_f16_attention
            && dispatch.head_dim == FLASH_CAUSAL_ATTENTION_HEAD_DIM
            && dispatch.num_attention_heads
                == dispatch.num_key_value_heads * FLASH_CAUSAL_ATTENTION_GQA_FACTOR;
        let mut steps = Vec::with_capacity(11);

        profile_full_attention_command_step(self, &mut steps, "attention_rms_norm", |commands| {
            commands.encode_rms_norm_f32(
                input.metal_buffer(),
                weights.core.input_layernorm_weight.metal_buffer(),
                scratch.attention_input.metal_buffer(),
                seq_len,
                hidden_size,
                dispatch.rms_norm_epsilon,
            )?;
            Ok(())
        })?;

        profile_full_attention_command_step(self, &mut steps, "qkv_projections", |commands| {
            if let Some(qkv_proj) = weights.core.qkv_proj.filter(|_| seq_len >= 64) {
                commands.encode_f32_to_f16(
                    scratch.attention_input.metal_buffer(),
                    &scratch.attention_input_f16,
                    hidden_elements,
                )?;
                commands.encode_linear_f16_input_mps_f32(
                    &scratch.attention_input_f16,
                    qkv_proj,
                    scratch.qkv_concat.metal_buffer(),
                    LinearF16F32Dispatch {
                        batch_size: seq_len,
                        in_features: hidden_size,
                        out_features: qkv_proj.out_features(),
                    },
                )?;
                commands.encode_split_full_attention_qkv_f32(
                    scratch.qkv_concat.metal_buffer(),
                    scratch.q_and_gate.metal_buffer(),
                    scratch.k_raw_flat.metal_buffer(),
                    scratch.v_flat.metal_buffer(),
                    SplitFullAttentionQkvF32Dispatch {
                        seq_len,
                        q_features: weights.core.q_proj.out_features(),
                        k_features: weights.core.k_proj.out_features(),
                        v_features: weights.core.v_proj.out_features(),
                    },
                )?;
            } else {
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.attention_input.metal_buffer(),
                    weights.core.q_proj,
                    None,
                    scratch.q_and_gate.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: hidden_size,
                        out_features: weights.core.q_proj.out_features(),
                        group_size: weights.core.q_proj.group_size(),
                        groups_per_row: weights.core.q_proj.groups_per_row(),
                    },
                )?;
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.attention_input.metal_buffer(),
                    weights.core.k_proj,
                    None,
                    scratch.k_raw_flat.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: hidden_size,
                        out_features: weights.core.k_proj.out_features(),
                        group_size: weights.core.k_proj.group_size(),
                        groups_per_row: weights.core.k_proj.groups_per_row(),
                    },
                )?;
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.attention_input.metal_buffer(),
                    weights.core.v_proj,
                    None,
                    scratch.v_flat.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: hidden_size,
                        out_features: weights.core.v_proj.out_features(),
                        group_size: weights.core.v_proj.group_size(),
                        groups_per_row: weights.core.v_proj.groups_per_row(),
                    },
                )?;
            }
            commands.encode_split_q_gate_f32(
                scratch.q_and_gate.metal_buffer(),
                scratch.q_raw.metal_buffer(),
                scratch.q_gate.metal_buffer(),
                SplitQGateF32Dispatch {
                    batch_size: seq_len,
                    num_heads: dispatch.num_attention_heads,
                    head_dim: dispatch.head_dim,
                },
            )?;
            Ok(())
        })?;

        profile_full_attention_command_step(self, &mut steps, "qk_norm_rope", |commands| {
            if use_f16_attention {
                commands.encode_qk_rms_norm_rope_f32_f16(
                    QkRmsNormRopeF32F16Buffers {
                        q_input: scratch.q_raw.metal_buffer(),
                        k_input: scratch.k_raw_flat.metal_buffer(),
                        q_weight: weights.core.q_norm_weight.metal_buffer(),
                        k_weight: weights.core.k_norm_weight.metal_buffer(),
                        q_output: scratch.q_rope.metal_buffer(),
                        k_output: scratch.k_rope.metal_buffer(),
                        q_output_f16: &scratch.q_rope_f16,
                        k_output_f16: &scratch.k_rope_f16,
                    },
                    qk_dispatch,
                    0,
                    use_flash_attention,
                )?;
            } else {
                commands.encode_qk_rms_norm_rope_f32(
                    QkRmsNormRopeF32Buffers {
                        q_input: scratch.q_raw.metal_buffer(),
                        k_input: scratch.k_raw_flat.metal_buffer(),
                        q_weight: weights.core.q_norm_weight.metal_buffer(),
                        k_weight: weights.core.k_norm_weight.metal_buffer(),
                        q_output: scratch.q_rope.metal_buffer(),
                        k_output: scratch.k_rope.metal_buffer(),
                    },
                    qk_dispatch,
                    0,
                )?;
            }
            Ok(())
        })?;

        if use_f16_attention {
            profile_full_attention_command_step(self, &mut steps, "v_to_f16", |commands| {
                if use_flash_attention {
                    commands.encode_f32_to_f16_head_major(
                        scratch.v_flat.metal_buffer(),
                        &scratch.v_flat_f16,
                        seq_len,
                        dispatch.num_key_value_heads,
                        dispatch.head_dim,
                    )?;
                } else {
                    commands.encode_f32_to_f16(
                        scratch.v_flat.metal_buffer(),
                        &scratch.v_flat_f16,
                        kv_attention_elements,
                    )?;
                }
                Ok(())
            })?;
            profile_full_attention_command_step(
                self,
                &mut steps,
                "causal_attention",
                |commands| {
                    if use_flash_attention {
                        commands.encode_causal_attention_f16_flash_f32(
                            &scratch.q_rope_f16,
                            &scratch.k_rope_f16,
                            &scratch.v_flat_f16,
                            scratch.context.metal_buffer(),
                            attention_dispatch,
                        )?;
                    } else {
                        commands.encode_causal_attention_f16_f32(
                            &scratch.q_rope_f16,
                            &scratch.k_rope_f16,
                            &scratch.v_flat_f16,
                            scratch.context.metal_buffer(),
                            attention_dispatch,
                        )?;
                    }
                    Ok(())
                },
            )?;
        } else {
            profile_full_attention_command_step(
                self,
                &mut steps,
                "causal_attention",
                |commands| {
                    commands.encode_causal_attention_f32(
                        scratch.q_rope.metal_buffer(),
                        scratch.k_rope.metal_buffer(),
                        scratch.v_flat.metal_buffer(),
                        scratch.context.metal_buffer(),
                        attention_dispatch,
                    )?;
                    Ok(())
                },
            )?;
        }

        profile_full_attention_command_step(self, &mut steps, "q_gate", |commands| {
            commands.encode_sigmoid_mul_f32(
                scratch.q_gate.metal_buffer(),
                scratch.context.metal_buffer(),
                scratch.gated_context.metal_buffer(),
                scratch.gated_context.element_count(),
            )?;
            Ok(())
        })?;

        profile_full_attention_command_step(self, &mut steps, "o_proj_residual", |commands| {
            if seq_len >= 64 && weights.core.o_proj.has_f16_values() {
                commands.encode_f32_to_f16(
                    scratch.gated_context.metal_buffer(),
                    &scratch.gated_context_f16,
                    attention_elements,
                )?;
                commands.encode_linear_q4_f16_input_mps_f32(
                    &scratch.gated_context_f16,
                    weights.core.o_proj,
                    scratch.attention_residual.metal_buffer(),
                    LinearF16F32Dispatch {
                        batch_size: seq_len,
                        in_features: weights.core.o_proj.in_features(),
                        out_features: hidden_size,
                    },
                )?;
                commands.encode_add_f32(
                    scratch.attention_residual.metal_buffer(),
                    input.metal_buffer(),
                    scratch.attention_residual.metal_buffer(),
                    hidden_elements,
                )?;
            } else {
                encode_linear_q4_f32_auto_residual(
                    commands,
                    scratch.gated_context.metal_buffer(),
                    weights.core.o_proj,
                    input.metal_buffer(),
                    scratch.attention_residual.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: weights.core.o_proj.in_features(),
                        out_features: hidden_size,
                        group_size: weights.core.o_proj.group_size(),
                        groups_per_row: weights.core.o_proj.groups_per_row(),
                    },
                )?;
            }
            Ok(())
        })?;

        profile_full_attention_command_step(
            self,
            &mut steps,
            "post_attention_rms_norm",
            |commands| {
                commands.encode_rms_norm_f32(
                    scratch.attention_residual.metal_buffer(),
                    weights.post_attention_layernorm_weight.metal_buffer(),
                    scratch.mlp_input.metal_buffer(),
                    seq_len,
                    hidden_size,
                    dispatch.rms_norm_epsilon,
                )?;
                Ok(())
            },
        )?;

        profile_full_attention_command_step(self, &mut steps, "mlp_gate_up", |commands| {
            if let Some(gate_up_proj) = weights.mlp_gate_up_proj.filter(|_| seq_len >= 64) {
                commands.encode_f32_to_f16(
                    scratch.mlp_input.metal_buffer(),
                    &scratch.mlp_input_f16,
                    hidden_elements,
                )?;
                commands.encode_linear_f16_input_mps_f32(
                    &scratch.mlp_input_f16,
                    gate_up_proj,
                    scratch.mlp_gate_up.metal_buffer(),
                    LinearF16F32Dispatch {
                        batch_size: seq_len,
                        in_features: hidden_size,
                        out_features: gate_up_proj.out_features(),
                    },
                )?;
                commands.encode_silu_mul_split_f32(
                    scratch.mlp_gate_up.metal_buffer(),
                    scratch.mlp_activated.metal_buffer(),
                    SiluMulSplitF32Dispatch {
                        batch_size: seq_len,
                        features: intermediate_size,
                    },
                )?;
            } else {
                let mlp_gate = scratch.mlp_gate.as_ref().ok_or_else(|| {
                    RuntimeError::new("full_attention profile mlp_gate fallback buffer is missing")
                })?;
                let mlp_up = scratch.mlp_up.as_ref().ok_or_else(|| {
                    RuntimeError::new("full_attention profile mlp_up fallback buffer is missing")
                })?;
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.mlp_input.metal_buffer(),
                    weights.mlp_gate_proj,
                    None,
                    mlp_gate.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: hidden_size,
                        out_features: weights.mlp_gate_proj.out_features(),
                        group_size: weights.mlp_gate_proj.group_size(),
                        groups_per_row: weights.mlp_gate_proj.groups_per_row(),
                    },
                )?;
                encode_linear_q4_f32_auto(
                    commands,
                    scratch.mlp_input.metal_buffer(),
                    weights.mlp_up_proj,
                    None,
                    mlp_up.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: hidden_size,
                        out_features: weights.mlp_up_proj.out_features(),
                        group_size: weights.mlp_up_proj.group_size(),
                        groups_per_row: weights.mlp_up_proj.groups_per_row(),
                    },
                )?;
                commands.encode_silu_mul_f32(
                    mlp_gate.metal_buffer(),
                    mlp_up.metal_buffer(),
                    scratch.mlp_activated.metal_buffer(),
                    scratch.mlp_activated.element_count(),
                )?;
            }
            Ok(())
        })?;

        profile_full_attention_command_step(self, &mut steps, "mlp_down_residual", |commands| {
            if seq_len >= 64 && weights.mlp_down_proj.has_f16_values() {
                commands.encode_f32_to_f16(
                    scratch.mlp_activated.metal_buffer(),
                    &scratch.mlp_activated_f16,
                    intermediate_elements,
                )?;
                commands.encode_linear_q4_f16_input_mps_f32(
                    &scratch.mlp_activated_f16,
                    weights.mlp_down_proj,
                    output.metal_buffer(),
                    LinearF16F32Dispatch {
                        batch_size: seq_len,
                        in_features: intermediate_size,
                        out_features: hidden_size,
                    },
                )?;
                commands.encode_add_f32(
                    output.metal_buffer(),
                    scratch.attention_residual.metal_buffer(),
                    output.metal_buffer(),
                    hidden_elements,
                )?;
            } else {
                encode_linear_q4_f32_auto_residual(
                    commands,
                    scratch.mlp_activated.metal_buffer(),
                    weights.mlp_down_proj,
                    scratch.attention_residual.metal_buffer(),
                    output.metal_buffer(),
                    LinearQ4F32Dispatch {
                        batch_size: seq_len,
                        in_features: intermediate_size,
                        out_features: hidden_size,
                        group_size: weights.mlp_down_proj.group_size(),
                        groups_per_row: weights.mlp_down_proj.groups_per_row(),
                    },
                )?;
            }
            Ok(())
        })?;

        profile_full_attention_command_step(self, &mut steps, "kv_cache_copy", |commands| {
            commands.encode_copy_f32(
                scratch.key().metal_buffer(),
                cache.k_buffer(),
                0,
                dst_element_offset,
                cache_element_count,
            )?;
            commands.encode_copy_f32(
                scratch.value().metal_buffer(),
                cache.v_buffer(),
                0,
                dst_element_offset,
                cache_element_count,
            )?;
            Ok(())
        })?;

        Ok(FullAttentionQ4F32PrefillProfile { steps })
    }

    fn encode_full_attention_q4_residual<'rt>(
        &'rt self,
        commands: &mut CommandBatch<'rt>,
        input: &Tensor<'rt>,
        weights: FullAttentionQ4F32CoreWeights<'_, 'rt>,
        dispatch: FullAttentionQ4F32Dispatch,
    ) -> Result<Tensor<'rt>> {
        validate_full_attention_q4_core_inputs(input, weights, dispatch)?;
        let input_dims = input.shape().dims();
        let seq_len = input_dims[0];
        let hidden_size = input_dims[1];
        let q_rows = seq_len
            .checked_mul(dispatch.num_attention_heads)
            .ok_or_else(|| RuntimeError::new("full_attention q row count overflow"))?;
        let kv_rows = seq_len
            .checked_mul(dispatch.num_key_value_heads)
            .ok_or_else(|| RuntimeError::new("full_attention kv row count overflow"))?;
        let attention_input = Tensor::empty_f32(self, [seq_len, hidden_size])?;
        let q_and_gate = Tensor::empty_f32(self, [seq_len, weights.q_proj.out_features()])?;
        let k_raw_flat = Tensor::empty_f32(self, [seq_len, weights.k_proj.out_features()])?;
        let v_flat = Tensor::empty_f32(self, [seq_len, weights.v_proj.out_features()])?;
        let q_raw = Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?;
        let q_gate = Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?;
        let q_rope = Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?;
        let k_rope = Tensor::empty_f32(self, [kv_rows, dispatch.head_dim])?;
        let context = Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?;
        let gated_context = Tensor::empty_f32(self, [q_rows, dispatch.head_dim])?;
        let output = Tensor::empty_f32(self, [seq_len, hidden_size])?;

        commands.encode_rms_norm_f32(
            input.metal_buffer(),
            weights.input_layernorm_weight.metal_buffer(),
            attention_input.metal_buffer(),
            seq_len,
            hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        encode_linear_q4_f32_auto(
            commands,
            attention_input.metal_buffer(),
            weights.q_proj,
            None,
            q_and_gate.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: hidden_size,
                out_features: weights.q_proj.out_features(),
                group_size: weights.q_proj.group_size(),
                groups_per_row: weights.q_proj.groups_per_row(),
            },
        )?;
        encode_linear_q4_f32_auto(
            commands,
            attention_input.metal_buffer(),
            weights.k_proj,
            None,
            k_raw_flat.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: hidden_size,
                out_features: weights.k_proj.out_features(),
                group_size: weights.k_proj.group_size(),
                groups_per_row: weights.k_proj.groups_per_row(),
            },
        )?;
        encode_linear_q4_f32_auto(
            commands,
            attention_input.metal_buffer(),
            weights.v_proj,
            None,
            v_flat.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: hidden_size,
                out_features: weights.v_proj.out_features(),
                group_size: weights.v_proj.group_size(),
                groups_per_row: weights.v_proj.groups_per_row(),
            },
        )?;
        commands.encode_split_q_gate_f32(
            q_and_gate.metal_buffer(),
            q_raw.metal_buffer(),
            q_gate.metal_buffer(),
            SplitQGateF32Dispatch {
                batch_size: seq_len,
                num_heads: dispatch.num_attention_heads,
                head_dim: dispatch.head_dim,
            },
        )?;
        commands.encode_qk_rms_norm_rope_f32(
            QkRmsNormRopeF32Buffers {
                q_input: q_raw.metal_buffer(),
                k_input: k_raw_flat.metal_buffer(),
                q_weight: weights.q_norm_weight.metal_buffer(),
                k_weight: weights.k_norm_weight.metal_buffer(),
                q_output: q_rope.metal_buffer(),
                k_output: k_rope.metal_buffer(),
            },
            QkRmsNormRopeF32Dispatch {
                seq_len,
                num_attention_heads: dispatch.num_attention_heads,
                num_key_value_heads: dispatch.num_key_value_heads,
                head_dim: dispatch.head_dim,
                rotary_dim: dispatch.rotary_dim,
                theta: dispatch.rope_theta,
                epsilon: dispatch.rms_norm_epsilon,
            },
            0,
        )?;
        commands.encode_causal_attention_f32(
            q_rope.metal_buffer(),
            k_rope.metal_buffer(),
            v_flat.metal_buffer(),
            context.metal_buffer(),
            CausalAttentionF32Dispatch {
                seq_len,
                num_heads: dispatch.num_attention_heads,
                num_kv_heads: dispatch.num_key_value_heads,
                head_dim: dispatch.head_dim,
            },
        )?;
        commands.encode_sigmoid_mul_f32(
            q_gate.metal_buffer(),
            context.metal_buffer(),
            gated_context.metal_buffer(),
            gated_context.element_count(),
        )?;
        encode_linear_q4_f32_auto_residual(
            commands,
            gated_context.metal_buffer(),
            weights.o_proj,
            input.metal_buffer(),
            output.metal_buffer(),
            LinearQ4F32Dispatch {
                batch_size: seq_len,
                in_features: weights.o_proj.in_features(),
                out_features: hidden_size,
                group_size: weights.o_proj.group_size(),
                groups_per_row: weights.o_proj.groups_per_row(),
            },
        )?;
        Ok(output)
    }

    fn encode_full_attention_q4_residual_into<'rt>(
        &'rt self,
        commands: &mut CommandBatch<'rt>,
        input: &Tensor<'rt>,
        weights: FullAttentionQ4F32CoreWeights<'_, 'rt>,
        dispatch: FullAttentionQ4F32Dispatch,
        scratch: &FullAttentionQ4F32Scratch<'rt>,
    ) -> Result<()> {
        validate_full_attention_q4_core_inputs(input, weights, dispatch)?;
        validate_full_attention_q4_scratch(input, scratch, dispatch, None)?;
        let input_dims = input.shape().dims();
        let seq_len = input_dims[0];
        let hidden_size = input_dims[1];
        let hidden_elements = seq_len
            .checked_mul(hidden_size)
            .ok_or_else(|| RuntimeError::new("full_attention hidden element overflow"))?;
        let attention_features = weights.o_proj.in_features();
        let attention_elements = seq_len
            .checked_mul(attention_features)
            .ok_or_else(|| RuntimeError::new("full_attention attention element overflow"))?;
        let kv_attention_elements = seq_len
            .checked_mul(dispatch.num_key_value_heads)
            .and_then(|value| value.checked_mul(dispatch.head_dim))
            .ok_or_else(|| RuntimeError::new("full_attention kv attention element overflow"))?;

        commands.encode_rms_norm_f32(
            input.metal_buffer(),
            weights.input_layernorm_weight.metal_buffer(),
            scratch.attention_input.metal_buffer(),
            seq_len,
            hidden_size,
            dispatch.rms_norm_epsilon,
        )?;
        if let Some(qkv_proj) = weights.qkv_proj.filter(|_| seq_len >= 64) {
            commands.encode_f32_to_f16(
                scratch.attention_input.metal_buffer(),
                &scratch.attention_input_f16,
                hidden_elements,
            )?;
            commands.encode_linear_f16_input_mps_f32(
                &scratch.attention_input_f16,
                qkv_proj,
                scratch.qkv_concat.metal_buffer(),
                LinearF16F32Dispatch {
                    batch_size: seq_len,
                    in_features: hidden_size,
                    out_features: qkv_proj.out_features(),
                },
            )?;
            commands.encode_split_full_attention_qkv_f32(
                scratch.qkv_concat.metal_buffer(),
                scratch.q_and_gate.metal_buffer(),
                scratch.k_raw_flat.metal_buffer(),
                scratch.v_flat.metal_buffer(),
                SplitFullAttentionQkvF32Dispatch {
                    seq_len,
                    q_features: weights.q_proj.out_features(),
                    k_features: weights.k_proj.out_features(),
                    v_features: weights.v_proj.out_features(),
                },
            )?;
        } else {
            encode_linear_q4_f32_auto(
                commands,
                scratch.attention_input.metal_buffer(),
                weights.q_proj,
                None,
                scratch.q_and_gate.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: hidden_size,
                    out_features: weights.q_proj.out_features(),
                    group_size: weights.q_proj.group_size(),
                    groups_per_row: weights.q_proj.groups_per_row(),
                },
            )?;
            encode_linear_q4_f32_auto(
                commands,
                scratch.attention_input.metal_buffer(),
                weights.k_proj,
                None,
                scratch.k_raw_flat.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: hidden_size,
                    out_features: weights.k_proj.out_features(),
                    group_size: weights.k_proj.group_size(),
                    groups_per_row: weights.k_proj.groups_per_row(),
                },
            )?;
            encode_linear_q4_f32_auto(
                commands,
                scratch.attention_input.metal_buffer(),
                weights.v_proj,
                None,
                scratch.v_flat.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: hidden_size,
                    out_features: weights.v_proj.out_features(),
                    group_size: weights.v_proj.group_size(),
                    groups_per_row: weights.v_proj.groups_per_row(),
                },
            )?;
        }
        commands.encode_split_q_gate_f32(
            scratch.q_and_gate.metal_buffer(),
            scratch.q_raw.metal_buffer(),
            scratch.q_gate.metal_buffer(),
            SplitQGateF32Dispatch {
                batch_size: seq_len,
                num_heads: dispatch.num_attention_heads,
                head_dim: dispatch.head_dim,
            },
        )?;
        let attention_dispatch = CausalAttentionF32Dispatch {
            seq_len,
            num_heads: dispatch.num_attention_heads,
            num_kv_heads: dispatch.num_key_value_heads,
            head_dim: dispatch.head_dim,
        };
        let use_f16_attention = seq_len >= 64;
        let use_flash_attention = use_f16_attention
            && dispatch.head_dim == FLASH_CAUSAL_ATTENTION_HEAD_DIM
            && dispatch.num_attention_heads
                == dispatch.num_key_value_heads * FLASH_CAUSAL_ATTENTION_GQA_FACTOR;
        let qk_dispatch = QkRmsNormRopeF32Dispatch {
            seq_len,
            num_attention_heads: dispatch.num_attention_heads,
            num_key_value_heads: dispatch.num_key_value_heads,
            head_dim: dispatch.head_dim,
            rotary_dim: dispatch.rotary_dim,
            theta: dispatch.rope_theta,
            epsilon: dispatch.rms_norm_epsilon,
        };
        if use_f16_attention {
            commands.encode_qk_rms_norm_rope_f32_f16(
                QkRmsNormRopeF32F16Buffers {
                    q_input: scratch.q_raw.metal_buffer(),
                    k_input: scratch.k_raw_flat.metal_buffer(),
                    q_weight: weights.q_norm_weight.metal_buffer(),
                    k_weight: weights.k_norm_weight.metal_buffer(),
                    q_output: scratch.q_rope.metal_buffer(),
                    k_output: scratch.k_rope.metal_buffer(),
                    q_output_f16: &scratch.q_rope_f16,
                    k_output_f16: &scratch.k_rope_f16,
                },
                qk_dispatch,
                0,
                use_flash_attention,
            )?;
        } else {
            commands.encode_qk_rms_norm_rope_f32(
                QkRmsNormRopeF32Buffers {
                    q_input: scratch.q_raw.metal_buffer(),
                    k_input: scratch.k_raw_flat.metal_buffer(),
                    q_weight: weights.q_norm_weight.metal_buffer(),
                    k_weight: weights.k_norm_weight.metal_buffer(),
                    q_output: scratch.q_rope.metal_buffer(),
                    k_output: scratch.k_rope.metal_buffer(),
                },
                qk_dispatch,
                0,
            )?;
        }
        if use_f16_attention {
            if use_flash_attention {
                commands.encode_f32_to_f16_head_major(
                    scratch.v_flat.metal_buffer(),
                    &scratch.v_flat_f16,
                    seq_len,
                    dispatch.num_key_value_heads,
                    dispatch.head_dim,
                )?;
                commands.encode_causal_attention_f16_flash_f32(
                    &scratch.q_rope_f16,
                    &scratch.k_rope_f16,
                    &scratch.v_flat_f16,
                    scratch.context.metal_buffer(),
                    attention_dispatch,
                )?;
            } else {
                commands.encode_f32_to_f16(
                    scratch.v_flat.metal_buffer(),
                    &scratch.v_flat_f16,
                    kv_attention_elements,
                )?;
                commands.encode_causal_attention_f16_f32(
                    &scratch.q_rope_f16,
                    &scratch.k_rope_f16,
                    &scratch.v_flat_f16,
                    scratch.context.metal_buffer(),
                    attention_dispatch,
                )?;
            }
        } else {
            commands.encode_causal_attention_f32(
                scratch.q_rope.metal_buffer(),
                scratch.k_rope.metal_buffer(),
                scratch.v_flat.metal_buffer(),
                scratch.context.metal_buffer(),
                attention_dispatch,
            )?;
        }
        commands.encode_sigmoid_mul_f32(
            scratch.q_gate.metal_buffer(),
            scratch.context.metal_buffer(),
            scratch.gated_context.metal_buffer(),
            scratch.gated_context.element_count(),
        )?;
        if seq_len >= 64 && weights.o_proj.has_f16_values() {
            commands.encode_f32_to_f16(
                scratch.gated_context.metal_buffer(),
                &scratch.gated_context_f16,
                attention_elements,
            )?;
            commands.encode_linear_q4_f16_input_mps_f32(
                &scratch.gated_context_f16,
                weights.o_proj,
                scratch.attention_residual.metal_buffer(),
                LinearF16F32Dispatch {
                    batch_size: seq_len,
                    in_features: weights.o_proj.in_features(),
                    out_features: hidden_size,
                },
            )?;
            commands.encode_add_f32(
                scratch.attention_residual.metal_buffer(),
                input.metal_buffer(),
                scratch.attention_residual.metal_buffer(),
                hidden_elements,
            )?;
        } else {
            encode_linear_q4_f32_auto_residual(
                commands,
                scratch.gated_context.metal_buffer(),
                weights.o_proj,
                input.metal_buffer(),
                scratch.attention_residual.metal_buffer(),
                LinearQ4F32Dispatch {
                    batch_size: seq_len,
                    in_features: weights.o_proj.in_features(),
                    out_features: hidden_size,
                    group_size: weights.o_proj.group_size(),
                    groups_per_row: weights.o_proj.groups_per_row(),
                },
            )?;
        }
        Ok(())
    }

    /// Gather q4 embedding rows for token ids into an f32 tensor shaped `[token_count, hidden]`.
    pub fn embedding_q4_fused<'rt>(
        &'rt self,
        token_ids: &[u32],
        weight: &MetalQ4AffineMatrix<'rt>,
    ) -> Result<Tensor<'rt>> {
        for token_id in token_ids {
            if (*token_id as usize) >= weight.out_features() {
                return Err(RuntimeError::new(format!(
                    "embedding_q4 token id {token_id} is outside vocab size {}",
                    weight.out_features()
                ))
                .into());
            }
        }
        let token_buffer = self.buffer_from_u32_slice(token_ids)?;
        let output = Tensor::empty_f32(self, [token_ids.len(), weight.in_features()])?;
        let mut commands = self.begin_commands()?;
        commands.encode_embedding_q4_f32(
            &token_buffer,
            weight,
            output.metal_buffer(),
            EmbeddingQ4F32Dispatch {
                token_count: token_ids.len(),
                vocab_size: weight.out_features(),
                hidden_size: weight.in_features(),
                group_size: weight.group_size(),
                groups_per_row: weight.groups_per_row(),
            },
        )?;
        commands.commit_and_wait()?;
        Ok(output)
    }

    /// Encode q4 embedding row gather into an existing command batch.
    pub fn encode_embedding_q4_f32_tensor<'rt>(
        &'rt self,
        commands: &mut CommandBatch<'rt>,
        inputs: EmbeddingQ4F32EncodeInputs<'_, 'rt>,
    ) -> Result<()> {
        let EmbeddingQ4F32EncodeInputs {
            token_ids,
            weight,
            output,
            dispatch,
        } = inputs;
        ensure_f32(output, "embedding_q4 output")?;
        let token_bytes = dispatch
            .token_count
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| RuntimeError::new("embedding_q4 token byte length overflow"))?;
        if token_ids.byte_len() != token_bytes {
            return Err(RuntimeError::new(format!(
                "embedding_q4 token buffer byte length {} does not match expected {token_bytes}",
                token_ids.byte_len()
            ))
            .into());
        }
        if dispatch.vocab_size != weight.out_features()
            || dispatch.hidden_size != weight.in_features()
            || dispatch.group_size != weight.group_size()
            || dispatch.groups_per_row != weight.groups_per_row()
        {
            return Err(RuntimeError::new("embedding_q4 dispatch does not match q4 weight").into());
        }
        if output.shape().dims() != [dispatch.token_count, dispatch.hidden_size] {
            return Err(RuntimeError::new(format!(
                "embedding_q4 output shape {:?} does not match expected [{}, {}]",
                output.shape().dims(),
                dispatch.token_count,
                dispatch.hidden_size
            ))
            .into());
        }
        commands.encode_embedding_q4_f32(token_ids, weight, output.metal_buffer(), dispatch)?;
        Ok(())
    }

    pub(super) fn as_raw(&self) -> *mut sys::IsMetalRuntime {
        self.raw.as_ptr()
    }
}

impl Drop for MetalRuntime {
    fn drop(&mut self) {
        unsafe {
            sys::is_metal_runtime_destroy(self.raw.as_ptr());
        }
    }
}

pub(super) fn call_native(call: impl FnOnce(&mut [u8; ERROR_BUFFER_LEN]) -> i32) -> Result<()> {
    let mut error = [0_u8; ERROR_BUFFER_LEN];
    if call(&mut error) != 0 {
        return Ok(());
    }

    let len = error.iter().position(|b| *b == 0).unwrap_or(error.len());
    let message = if len == 0 {
        "native Metal call failed without an error message".to_owned()
    } else {
        String::from_utf8_lossy(&error[..len]).into_owned()
    };
    Err(RuntimeError::new(message).into())
}

fn ensure_f32(tensor: &Tensor<'_>, name: &str) -> Result<()> {
    if tensor.dtype() != DType::F32 {
        return Err(RuntimeError::new(format!(
            "{name} expected dtype F32, got {:?}",
            tensor.dtype()
        ))
        .into());
    }
    Ok(())
}

fn validate_rms_norm_f32_input(input: &Tensor<'_>, weight: &Tensor<'_>) -> Result<(usize, usize)> {
    ensure_f32(input, "rms_norm input")?;
    ensure_f32(weight, "rms_norm weight")?;
    let input_dims = input.shape().dims();
    let hidden = *input_dims
        .last()
        .ok_or_else(|| RuntimeError::new("rms_norm input must have rank >= 1"))?;
    if hidden == 0 {
        return Err(RuntimeError::new("rms_norm hidden dimension must be > 0").into());
    }
    if weight.shape().dims() != [hidden] {
        return Err(RuntimeError::new(format!(
            "rms_norm weight shape {:?} does not match hidden dimension {hidden}",
            weight.shape().dims()
        ))
        .into());
    }
    Ok((input.element_count() / hidden, hidden))
}

fn validate_tensor_copy_range(
    tensor: &Tensor<'_>,
    element_offset: usize,
    count: usize,
    name: &str,
) -> Result<()> {
    let end = element_offset
        .checked_add(count)
        .ok_or_else(|| RuntimeError::new(format!("{name} copy range overflow")))?;
    if end > tensor.element_count() {
        return Err(RuntimeError::new(format!(
            "{name} copy range [{element_offset}, {end}) exceeds tensor element count {}",
            tensor.element_count()
        ))
        .into());
    }
    Ok(())
}

fn validate_linear_q4_input(
    input: &Tensor<'_>,
    weight: &MetalQ4AffineMatrix<'_>,
    bias: Option<&Tensor<'_>>,
) -> Result<(usize, usize)> {
    ensure_f32(input, "linear_q4 input")?;
    let input_dims = input.shape().dims();
    if input_dims.len() != 2 {
        return Err(RuntimeError::new(format!(
            "linear_q4 input must have rank 2, got shape {input_dims:?}"
        ))
        .into());
    }
    let batch_size = input_dims[0];
    let in_features = input_dims[1];
    if in_features != weight.in_features() {
        return Err(RuntimeError::new(format!(
            "linear_q4 input features {in_features} do not match q4 weight input features {}",
            weight.in_features()
        ))
        .into());
    }
    if let Some(bias) = bias {
        ensure_f32(bias, "linear_q4 bias")?;
        if bias.shape().dims() != [weight.out_features()] {
            return Err(RuntimeError::new(format!(
                "linear_q4 bias shape {:?} does not match out_features {}",
                bias.shape().dims(),
                weight.out_features()
            ))
            .into());
        }
    }
    Ok((batch_size, in_features))
}

fn f16_byte_len(elements: usize, op: &str) -> Result<usize> {
    elements
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| RuntimeError::new(format!("{op} byte length overflow")).into())
}

fn profile_command_step<'rt, F>(
    runtime: &'rt MetalRuntime,
    steps: &mut Vec<LinearAttentionQ4F32PrefillProfileStep>,
    name: &'static str,
    encode: F,
) -> Result<()>
where
    F: FnOnce(&mut CommandBatch<'rt>) -> Result<()>,
{
    let mut commands = runtime.begin_commands()?;
    let start = Instant::now();
    encode(&mut commands)?;
    commands.commit_and_wait()?;
    steps.push(LinearAttentionQ4F32PrefillProfileStep {
        name,
        elapsed: start.elapsed(),
    });
    Ok(())
}

fn profile_full_attention_command_step<'rt, F>(
    runtime: &'rt MetalRuntime,
    steps: &mut Vec<FullAttentionQ4F32PrefillProfileStep>,
    name: &'static str,
    encode: F,
) -> Result<()>
where
    F: FnOnce(&mut CommandBatch<'rt>) -> Result<()>,
{
    let mut commands = runtime.begin_commands()?;
    let start = Instant::now();
    encode(&mut commands)?;
    commands.commit_and_wait()?;
    steps.push(FullAttentionQ4F32PrefillProfileStep {
        name,
        elapsed: start.elapsed(),
    });
    Ok(())
}

fn encode_linear_q4_f32_auto<'rt>(
    commands: &mut CommandBatch<'rt>,
    input: &MetalBuffer<'rt>,
    weight: &MetalQ4AffineMatrix<'rt>,
    bias: Option<&MetalBuffer<'rt>>,
    output: &MetalBuffer<'rt>,
    dispatch: LinearQ4F32Dispatch,
) -> Result<()> {
    if bias.is_none() && dispatch.batch_size >= 64 && weight.has_f16_values() {
        commands.encode_linear_q4_f16_mps_f32(input, weight, output, dispatch)?;
    } else if bias.is_none()
        && dispatch.group_size == 64
        && dispatch.in_features.is_multiple_of(512)
        && dispatch.out_features.is_multiple_of(16)
    {
        commands.encode_linear_q4_f32_qmv_fast(input, weight, bias, output, dispatch)?;
    } else {
        commands.encode_linear_q4_f32(input, weight, bias, output, dispatch)?;
    }
    Ok(())
}

fn encode_linear_q4_f32_auto_residual<'rt>(
    commands: &mut CommandBatch<'rt>,
    input: &MetalBuffer<'rt>,
    weight: &MetalQ4AffineMatrix<'rt>,
    residual: &MetalBuffer<'rt>,
    output: &MetalBuffer<'rt>,
    dispatch: LinearQ4F32Dispatch,
) -> Result<()> {
    if dispatch.batch_size >= 64 && weight.has_f16_values() {
        commands.encode_linear_q4_f16_mps_f32(input, weight, output, dispatch)?;
        commands.encode_add_f32(
            output,
            residual,
            output,
            dispatch.batch_size * dispatch.out_features,
        )?;
    } else {
        commands
            .encode_linear_q4_f32_qmv_fast_residual(input, weight, residual, output, dispatch)?;
    }
    Ok(())
}

fn encode_linear_q4_f32_qmv_fast_checked<'rt>(
    commands: &mut CommandBatch<'rt>,
    input: &Tensor<'rt>,
    weight: &MetalQ4AffineMatrix<'rt>,
    output: &Tensor<'rt>,
    batch_size: usize,
    in_features: usize,
) -> Result<()> {
    commands.encode_linear_q4_f32_qmv_fast(
        input.metal_buffer(),
        weight,
        None,
        output.metal_buffer(),
        LinearQ4F32Dispatch {
            batch_size,
            in_features,
            out_features: weight.out_features(),
            group_size: weight.group_size(),
            groups_per_row: weight.groups_per_row(),
        },
    )?;
    Ok(())
}

fn encode_linear_q4_f32_qmv_fast_residual_checked<'rt>(
    commands: &mut CommandBatch<'rt>,
    input: &Tensor<'rt>,
    weight: &MetalQ4AffineMatrix<'rt>,
    residual: &Tensor<'rt>,
    output: &Tensor<'rt>,
    batch_size: usize,
    in_features: usize,
) -> Result<()> {
    commands.encode_linear_q4_f32_qmv_fast_residual(
        input.metal_buffer(),
        weight,
        residual.metal_buffer(),
        output.metal_buffer(),
        LinearQ4F32Dispatch {
            batch_size,
            in_features,
            out_features: weight.out_features(),
            group_size: weight.group_size(),
            groups_per_row: weight.groups_per_row(),
        },
    )?;
    Ok(())
}

fn validate_linear_attention_q4_prefill_inputs(
    input: &Tensor<'_>,
    weights: LinearAttentionQ4F32BlockWeights<'_, '_>,
    dispatch: LinearAttentionQ4F32Dispatch,
    recurrent_state: &Tensor<'_>,
    conv_history: &Tensor<'_>,
) -> Result<usize> {
    validate_linear_attention_q4_common_inputs(
        input,
        weights,
        dispatch,
        recurrent_state,
        conv_history,
    )?;
    let input_dims = input.shape().dims();
    let seq_len = input_dims[0];
    if seq_len == 0 {
        return Err(RuntimeError::new("linear_attention prefill seq_len must be > 0").into());
    }
    Ok(seq_len)
}

fn validate_linear_attention_q4_decode_inputs(
    input: &Tensor<'_>,
    weights: LinearAttentionQ4F32BlockWeights<'_, '_>,
    dispatch: LinearAttentionQ4F32Dispatch,
    recurrent_state: &Tensor<'_>,
    conv_history: &Tensor<'_>,
    history_len: usize,
) -> Result<()> {
    validate_linear_attention_q4_common_inputs(
        input,
        weights,
        dispatch,
        recurrent_state,
        conv_history,
    )?;
    if input.shape().dims()[0] != 1 {
        return Err(RuntimeError::new(format!(
            "linear_attention decode input shape {:?} does not match expected [1, {}]",
            input.shape().dims(),
            dispatch.hidden_size
        ))
        .into());
    }
    let history_capacity = dispatch.conv_kernel_dim - 1;
    if history_len > history_capacity {
        return Err(RuntimeError::new(format!(
            "linear_attention decode history_len {history_len} exceeds capacity {history_capacity}"
        ))
        .into());
    }
    Ok(())
}

fn validate_one_token_output_tensor(
    output: &Tensor<'_>,
    hidden_size: usize,
    op: &str,
) -> Result<()> {
    ensure_f32(output, op)?;
    if output.shape().dims() != [1, hidden_size] {
        return Err(RuntimeError::new(format!(
            "{op} shape {:?} does not match expected [1, {hidden_size}]",
            output.shape().dims()
        ))
        .into());
    }
    Ok(())
}

fn validate_linear_attention_q4_prefill_scratch(
    scratch: &LinearAttentionQ4F32PrefillScratch<'_>,
    weights: LinearAttentionQ4F32BlockWeights<'_, '_>,
    dispatch: LinearAttentionQ4F32Dispatch,
) -> Result<()> {
    let seq_len = scratch.seq_len();
    let q_rows = seq_len
        .checked_mul(dispatch.num_key_heads)
        .ok_or_else(|| RuntimeError::new("linear_attention prefill scratch q row overflow"))?;
    let v_rows = seq_len
        .checked_mul(dispatch.num_value_heads)
        .ok_or_else(|| RuntimeError::new("linear_attention prefill scratch value row overflow"))?;
    let intermediate_size = weights.mlp_gate_proj.out_features();
    for (name, tensor, expected_shape) in [
        (
            "linear prefill attention_input",
            &scratch.attention_input,
            vec![seq_len, dispatch.hidden_size],
        ),
        (
            "linear prefill qkv",
            &scratch.qkv,
            vec![seq_len, dispatch.qkv_features],
        ),
        (
            "linear prefill z",
            &scratch.z,
            vec![seq_len, dispatch.value_features],
        ),
        (
            "linear prefill a",
            &scratch.a,
            vec![seq_len, dispatch.num_value_heads],
        ),
        (
            "linear prefill b",
            &scratch.b,
            vec![seq_len, dispatch.num_value_heads],
        ),
        (
            "linear prefill gate_decay",
            &scratch.gate_decay,
            vec![seq_len, dispatch.num_value_heads],
        ),
        (
            "linear prefill gate_beta",
            &scratch.gate_beta,
            vec![seq_len, dispatch.num_value_heads],
        ),
        (
            "linear prefill conv_out",
            &scratch.conv_out,
            vec![seq_len, dispatch.qkv_features],
        ),
        (
            "linear prefill q_raw",
            &scratch.q_raw,
            vec![q_rows, dispatch.key_head_dim],
        ),
        (
            "linear prefill k_raw",
            &scratch.k_raw,
            vec![q_rows, dispatch.key_head_dim],
        ),
        (
            "linear prefill v",
            &scratch.v,
            vec![v_rows, dispatch.value_head_dim],
        ),
        (
            "linear prefill q",
            &scratch.q,
            vec![q_rows, dispatch.key_head_dim],
        ),
        (
            "linear prefill k",
            &scratch.k,
            vec![q_rows, dispatch.key_head_dim],
        ),
        (
            "linear prefill y",
            &scratch.y,
            vec![v_rows, dispatch.value_head_dim],
        ),
        (
            "linear prefill normed",
            &scratch.normed,
            vec![v_rows, dispatch.value_head_dim],
        ),
        (
            "linear prefill attention_residual",
            &scratch.attention_residual,
            vec![seq_len, dispatch.hidden_size],
        ),
        (
            "linear prefill mlp_input",
            &scratch.mlp_input,
            vec![seq_len, dispatch.hidden_size],
        ),
        (
            "linear prefill mlp_gate",
            &scratch.mlp_gate,
            vec![seq_len, intermediate_size],
        ),
        (
            "linear prefill block_output",
            &scratch.block_output,
            vec![seq_len, dispatch.hidden_size],
        ),
    ] {
        ensure_f32(tensor, name)?;
        if tensor.shape().dims() != expected_shape {
            return Err(RuntimeError::new(format!(
                "{name} shape {:?} does not match expected {expected_shape:?}",
                tensor.shape().dims()
            ))
            .into());
        }
    }
    if weights.in_proj_concat.is_some() && seq_len >= 64 {
        let hidden_elements = seq_len.checked_mul(dispatch.hidden_size).ok_or_else(|| {
            RuntimeError::new("linear_attention prefill scratch hidden element overflow")
        })?;
        let expected_attention_input_f16_bytes = f16_byte_len(
            hidden_elements,
            "linear_attention prefill scratch attention_input f16",
        )?;
        let attention_input_f16 = scratch.attention_input_f16.as_ref().ok_or_else(|| {
            RuntimeError::new(
                "linear_attention prefill scratch attention_input_f16 buffer is missing",
            )
        })?;
        if attention_input_f16.byte_len() != expected_attention_input_f16_bytes {
            return Err(RuntimeError::new(format!(
                "linear_attention prefill scratch attention_input_f16 byte_len {} does not match expected {expected_attention_input_f16_bytes}",
                attention_input_f16.byte_len()
            ))
            .into());
        }
        let input_projection_features = dispatch
            .qkv_features
            .checked_add(dispatch.value_features)
            .and_then(|value| value.checked_add(dispatch.num_value_heads))
            .and_then(|value| value.checked_add(dispatch.num_value_heads))
            .ok_or_else(|| {
                RuntimeError::new(
                    "linear_attention prefill scratch input projection feature overflow",
                )
            })?;
        let input_proj_concat = scratch.input_proj_concat.as_ref().ok_or_else(|| {
            RuntimeError::new(
                "linear_attention prefill scratch input_proj_concat buffer is missing",
            )
        })?;
        ensure_f32(input_proj_concat, "linear prefill input_proj_concat")?;
        if input_proj_concat.shape().dims() != [seq_len, input_projection_features] {
            return Err(RuntimeError::new(format!(
                "linear prefill input_proj_concat shape {:?} does not match expected [{seq_len}, {input_projection_features}]",
                input_proj_concat.shape().dims()
            ))
            .into());
        }
    } else if scratch.attention_input_f16.is_some() || scratch.input_proj_concat.is_some() {
        return Err(RuntimeError::new(
            "linear_attention prefill fallback scratch must not allocate input concat buffers",
        )
        .into());
    }
    if weights.mlp_gate_up_proj.is_some() && seq_len >= 64 {
        let hidden_elements = seq_len.checked_mul(dispatch.hidden_size).ok_or_else(|| {
            RuntimeError::new("linear_attention prefill scratch hidden element overflow")
        })?;
        let expected_mlp_input_f16_bytes = f16_byte_len(
            hidden_elements,
            "linear_attention prefill scratch mlp_input f16",
        )?;
        let mlp_input_f16 = scratch.mlp_input_f16.as_ref().ok_or_else(|| {
            RuntimeError::new("linear_attention prefill scratch mlp_input_f16 buffer is missing")
        })?;
        if mlp_input_f16.byte_len() != expected_mlp_input_f16_bytes {
            return Err(RuntimeError::new(format!(
                "linear_attention prefill scratch mlp_input_f16 byte_len {} does not match expected {expected_mlp_input_f16_bytes}",
                mlp_input_f16.byte_len()
            ))
            .into());
        }
        let gate_up_features = intermediate_size.checked_mul(2).ok_or_else(|| {
            RuntimeError::new("linear_attention prefill scratch gate/up feature overflow")
        })?;
        let mlp_gate_up = scratch.mlp_gate_up.as_ref().ok_or_else(|| {
            RuntimeError::new("linear_attention prefill scratch mlp_gate_up buffer is missing")
        })?;
        ensure_f32(mlp_gate_up, "linear prefill mlp_gate_up")?;
        if mlp_gate_up.shape().dims() != [seq_len, gate_up_features] {
            return Err(RuntimeError::new(format!(
                "linear prefill mlp_gate_up shape {:?} does not match expected [{seq_len}, {gate_up_features}]",
                mlp_gate_up.shape().dims()
            ))
            .into());
        }
        if scratch.mlp_up.is_some() {
            return Err(RuntimeError::new(
                "linear_attention prefill concat scratch must not allocate mlp_up fallback buffer",
            )
            .into());
        }
    } else {
        if scratch.mlp_input_f16.is_some() || scratch.mlp_gate_up.is_some() {
            return Err(RuntimeError::new(
                "linear_attention prefill fallback scratch must not allocate concat buffers",
            )
            .into());
        }
        let mlp_up = scratch.mlp_up.as_ref().ok_or_else(|| {
            RuntimeError::new("linear_attention prefill scratch mlp_up buffer is missing")
        })?;
        ensure_f32(mlp_up, "linear prefill mlp_up")?;
        if mlp_up.shape().dims() != [seq_len, intermediate_size] {
            return Err(RuntimeError::new(format!(
                "linear prefill mlp_up shape {:?} does not match expected [{seq_len}, {intermediate_size}]",
                mlp_up.shape().dims()
            ))
            .into());
        }
    }
    Ok(())
}

fn validate_linear_attention_q4_decode_scratch(
    scratch: &LinearAttentionQ4F32DecodeScratch<'_>,
    weights: LinearAttentionQ4F32BlockWeights<'_, '_>,
    dispatch: LinearAttentionQ4F32Dispatch,
) -> Result<()> {
    let q_rows = dispatch.num_key_heads;
    let v_rows = dispatch.num_value_heads;
    let intermediate_size = weights.mlp_gate_proj.out_features();
    for (name, tensor, expected_shape) in [
        (
            "linear decode attention_input",
            &scratch.attention_input,
            vec![1, dispatch.hidden_size],
        ),
        (
            "linear decode qkv",
            &scratch.qkv,
            vec![1, dispatch.qkv_features],
        ),
        (
            "linear decode z",
            &scratch.z,
            vec![1, dispatch.value_features],
        ),
        (
            "linear decode a",
            &scratch.a,
            vec![1, dispatch.num_value_heads],
        ),
        (
            "linear decode b",
            &scratch.b,
            vec![1, dispatch.num_value_heads],
        ),
        (
            "linear decode conv_out",
            &scratch.conv_out,
            vec![1, dispatch.qkv_features],
        ),
        (
            "linear decode q_raw",
            &scratch.q_raw,
            vec![q_rows, dispatch.key_head_dim],
        ),
        (
            "linear decode k_raw",
            &scratch.k_raw,
            vec![q_rows, dispatch.key_head_dim],
        ),
        (
            "linear decode v",
            &scratch.v,
            vec![v_rows, dispatch.value_head_dim],
        ),
        (
            "linear decode q",
            &scratch.q,
            vec![q_rows, dispatch.key_head_dim],
        ),
        (
            "linear decode k",
            &scratch.k,
            vec![q_rows, dispatch.key_head_dim],
        ),
        (
            "linear decode y",
            &scratch.y,
            vec![v_rows, dispatch.value_head_dim],
        ),
        (
            "linear decode normed",
            &scratch.normed,
            vec![v_rows, dispatch.value_head_dim],
        ),
        (
            "linear decode gated_heads",
            &scratch.gated_heads,
            vec![v_rows, dispatch.value_head_dim],
        ),
        (
            "linear decode attention_residual",
            &scratch.attention_residual,
            vec![1, dispatch.hidden_size],
        ),
        (
            "linear decode mlp_input",
            &scratch.mlp_input,
            vec![1, dispatch.hidden_size],
        ),
        (
            "linear decode mlp_gate",
            &scratch.mlp_gate,
            vec![1, intermediate_size],
        ),
        (
            "linear decode mlp_up",
            &scratch.mlp_up,
            vec![1, intermediate_size],
        ),
        (
            "linear decode mlp_activated",
            &scratch.mlp_activated,
            vec![1, intermediate_size],
        ),
        (
            "linear decode block_output",
            &scratch.block_output,
            vec![1, dispatch.hidden_size],
        ),
    ] {
        ensure_f32(tensor, name)?;
        if tensor.shape().dims() != expected_shape {
            return Err(RuntimeError::new(format!(
                "{name} shape {:?} does not match expected {expected_shape:?}",
                tensor.shape().dims()
            ))
            .into());
        }
    }
    Ok(())
}

fn validate_linear_attention_q4_common_inputs(
    input: &Tensor<'_>,
    weights: LinearAttentionQ4F32BlockWeights<'_, '_>,
    dispatch: LinearAttentionQ4F32Dispatch,
    recurrent_state: &Tensor<'_>,
    conv_history: &Tensor<'_>,
) -> Result<()> {
    ensure_f32(input, "linear_attention input")?;
    validate_linear_attention_q4_dispatch(dispatch)?;
    let input_dims = input.shape().dims();
    if input_dims.len() != 2 || input_dims[1] != dispatch.hidden_size {
        return Err(RuntimeError::new(format!(
            "linear_attention input shape {input_dims:?} does not match expected [seq_len, {}]",
            dispatch.hidden_size
        ))
        .into());
    }
    validate_linear_attention_q4_dense_weights(weights, dispatch)?;
    validate_linear_attention_q4_projection_shapes(weights, dispatch)?;
    let expected_state_rows = dispatch
        .num_value_heads
        .checked_mul(dispatch.value_head_dim)
        .ok_or_else(|| RuntimeError::new("linear_attention state row count overflow"))?;
    if recurrent_state.shape().dims() != [expected_state_rows, dispatch.key_head_dim] {
        return Err(RuntimeError::new(format!(
            "linear_attention recurrent_state shape {:?} does not match expected [{expected_state_rows}, {}]",
            recurrent_state.shape().dims(),
            dispatch.key_head_dim
        ))
        .into());
    }
    let expected_history_rows = dispatch.conv_kernel_dim - 1;
    if conv_history.shape().dims() != [expected_history_rows, dispatch.qkv_features] {
        return Err(RuntimeError::new(format!(
            "linear_attention conv_history shape {:?} does not match expected [{expected_history_rows}, {}]",
            conv_history.shape().dims(),
            dispatch.qkv_features
        ))
        .into());
    }
    Ok(())
}

fn validate_linear_attention_q4_dispatch(dispatch: LinearAttentionQ4F32Dispatch) -> Result<()> {
    if dispatch.hidden_size == 0
        || dispatch.num_key_heads == 0
        || dispatch.num_value_heads == 0
        || dispatch.key_head_dim == 0
        || dispatch.value_head_dim == 0
        || dispatch.qkv_features == 0
        || dispatch.value_features == 0
        || dispatch.conv_kernel_dim == 0
    {
        return Err(RuntimeError::new("linear_attention dispatch dimensions must be > 0").into());
    }
    if !dispatch
        .num_value_heads
        .is_multiple_of(dispatch.num_key_heads)
    {
        return Err(RuntimeError::new(format!(
            "linear_attention num_value_heads {} must be divisible by num_key_heads {}",
            dispatch.num_value_heads, dispatch.num_key_heads
        ))
        .into());
    }
    let expected_qkv = dispatch
        .num_key_heads
        .checked_mul(dispatch.key_head_dim)
        .and_then(|value| value.checked_mul(2))
        .and_then(|value| value.checked_add(dispatch.num_value_heads * dispatch.value_head_dim))
        .ok_or_else(|| RuntimeError::new("linear_attention qkv feature count overflow"))?;
    if dispatch.qkv_features != expected_qkv {
        return Err(RuntimeError::new(format!(
            "linear_attention qkv_features {} does not match expected {expected_qkv}",
            dispatch.qkv_features
        ))
        .into());
    }
    let expected_value_features = dispatch
        .num_value_heads
        .checked_mul(dispatch.value_head_dim)
        .ok_or_else(|| RuntimeError::new("linear_attention value feature count overflow"))?;
    if dispatch.value_features != expected_value_features {
        return Err(RuntimeError::new(format!(
            "linear_attention value_features {} does not match expected {expected_value_features}",
            dispatch.value_features
        ))
        .into());
    }
    Ok(())
}

fn validate_linear_attention_q4_dense_weights(
    weights: LinearAttentionQ4F32BlockWeights<'_, '_>,
    dispatch: LinearAttentionQ4F32Dispatch,
) -> Result<()> {
    for (name, tensor, expected_shape) in [
        (
            "linear_attention input layernorm weight",
            weights.input_layernorm_weight,
            vec![dispatch.hidden_size],
        ),
        (
            "linear_attention post attention layernorm weight",
            weights.post_attention_layernorm_weight,
            vec![dispatch.hidden_size],
        ),
        (
            "linear_attention a_log",
            weights.a_log,
            vec![dispatch.num_value_heads],
        ),
        (
            "linear_attention dt_bias",
            weights.dt_bias,
            vec![dispatch.num_value_heads],
        ),
        (
            "linear_attention linear_attn_norm_weight",
            weights.linear_attn_norm_weight,
            vec![dispatch.value_head_dim],
        ),
        (
            "linear_attention q_norm_weight",
            weights.q_norm_weight,
            vec![dispatch.key_head_dim],
        ),
        (
            "linear_attention k_norm_weight",
            weights.k_norm_weight,
            vec![dispatch.key_head_dim],
        ),
    ] {
        ensure_f32(tensor, name)?;
        if tensor.shape().dims() != expected_shape {
            return Err(RuntimeError::new(format!(
                "{name} shape {:?} does not match expected {expected_shape:?}",
                tensor.shape().dims()
            ))
            .into());
        }
    }
    ensure_f32(weights.conv1d_weight, "linear_attention conv1d_weight")?;
    if weights.conv1d_weight.shape().dims() != [dispatch.qkv_features, dispatch.conv_kernel_dim, 1]
    {
        return Err(RuntimeError::new(format!(
            "linear_attention conv1d_weight shape {:?} does not match expected [{}, {}, 1]",
            weights.conv1d_weight.shape().dims(),
            dispatch.qkv_features,
            dispatch.conv_kernel_dim
        ))
        .into());
    }
    Ok(())
}

fn validate_linear_attention_q4_projection_shapes(
    weights: LinearAttentionQ4F32BlockWeights<'_, '_>,
    dispatch: LinearAttentionQ4F32Dispatch,
) -> Result<()> {
    validate_qmv_fast_projection(
        "linear_attention in_proj_qkv",
        weights.in_proj_qkv,
        dispatch.hidden_size,
        dispatch.qkv_features,
    )?;
    validate_qmv_fast_projection(
        "linear_attention in_proj_z",
        weights.in_proj_z,
        dispatch.hidden_size,
        dispatch.value_features,
    )?;
    validate_qmv_fast_projection(
        "linear_attention in_proj_a",
        weights.in_proj_a,
        dispatch.hidden_size,
        dispatch.num_value_heads,
    )?;
    validate_qmv_fast_projection(
        "linear_attention in_proj_b",
        weights.in_proj_b,
        dispatch.hidden_size,
        dispatch.num_value_heads,
    )?;
    if let Some(in_proj_concat) = weights.in_proj_concat {
        let expected_out = dispatch
            .qkv_features
            .checked_add(dispatch.value_features)
            .and_then(|value| value.checked_add(dispatch.num_value_heads))
            .and_then(|value| value.checked_add(dispatch.num_value_heads))
            .ok_or_else(|| RuntimeError::new("linear_attention input concat feature overflow"))?;
        if in_proj_concat.in_features() != dispatch.hidden_size
            || in_proj_concat.out_features() != expected_out
        {
            return Err(RuntimeError::new(format!(
                "linear_attention input concat shape [{},{}] does not match expected [{expected_out},{}]",
                in_proj_concat.out_features(),
                in_proj_concat.in_features(),
                dispatch.hidden_size
            ))
            .into());
        }
    }
    validate_qmv_fast_projection(
        "linear_attention out_proj",
        weights.out_proj,
        dispatch.value_features,
        dispatch.hidden_size,
    )?;
    validate_qmv_fast_projection(
        "linear_attention mlp_gate_proj",
        weights.mlp_gate_proj,
        dispatch.hidden_size,
        weights.mlp_gate_proj.out_features(),
    )?;
    validate_qmv_fast_projection(
        "linear_attention mlp_up_proj",
        weights.mlp_up_proj,
        dispatch.hidden_size,
        weights.mlp_gate_proj.out_features(),
    )?;
    validate_qmv_fast_projection(
        "linear_attention mlp_down_proj",
        weights.mlp_down_proj,
        weights.mlp_gate_proj.out_features(),
        dispatch.hidden_size,
    )?;
    if let Some(gate_up) = weights.mlp_gate_up_proj {
        let expected_out = weights
            .mlp_gate_proj
            .out_features()
            .checked_mul(2)
            .ok_or_else(|| RuntimeError::new("linear_attention mlp gate/up feature overflow"))?;
        if gate_up.in_features() != dispatch.hidden_size || gate_up.out_features() != expected_out {
            return Err(RuntimeError::new(format!(
                "linear_attention mlp gate/up concat shape [{},{}] does not match expected [{expected_out},{}]",
                gate_up.out_features(),
                gate_up.in_features(),
                dispatch.hidden_size
            ))
            .into());
        }
    }
    Ok(())
}

fn validate_qmv_fast_projection(
    name: &str,
    weight: &MetalQ4AffineMatrix<'_>,
    in_features: usize,
    out_features: usize,
) -> Result<()> {
    if weight.in_features() != in_features || weight.out_features() != out_features {
        return Err(RuntimeError::new(format!(
            "{name} shape [{}, {}] does not match expected [{out_features}, {in_features}]",
            weight.out_features(),
            weight.in_features()
        ))
        .into());
    }
    if weight.group_size() != 64
        || !in_features.is_multiple_of(512)
        || !out_features.is_multiple_of(16)
    {
        return Err(RuntimeError::new(format!(
            "{name} requires qmv_fast group64 with in_features multiple of 512 and out_features multiple of 16"
        ))
        .into());
    }
    Ok(())
}

fn validate_full_attention_q4_core_inputs(
    input: &Tensor<'_>,
    weights: FullAttentionQ4F32CoreWeights<'_, '_>,
    dispatch: FullAttentionQ4F32Dispatch,
) -> Result<()> {
    ensure_f32(input, "full_attention input")?;
    ensure_f32(
        weights.input_layernorm_weight,
        "full_attention input layernorm weight",
    )?;
    ensure_f32(weights.q_norm_weight, "full_attention q norm weight")?;
    ensure_f32(weights.k_norm_weight, "full_attention k norm weight")?;
    let input_dims = input.shape().dims();
    if input_dims.len() != 2 {
        return Err(RuntimeError::new(format!(
            "full_attention input must have rank 2, got shape {input_dims:?}"
        ))
        .into());
    }
    let seq_len = input_dims[0];
    let hidden_size = input_dims[1];
    if seq_len == 0 || hidden_size == 0 {
        return Err(RuntimeError::new("full_attention input dimensions must be > 0").into());
    }
    validate_full_attention_q4_dispatch(dispatch)?;
    if weights.input_layernorm_weight.shape().dims() != [hidden_size] {
        return Err(RuntimeError::new(format!(
            "full_attention input layernorm weight shape {:?} does not match hidden size {hidden_size}",
            weights.input_layernorm_weight.shape().dims()
        ))
        .into());
    }
    if weights.q_norm_weight.shape().dims() != [dispatch.head_dim] {
        return Err(RuntimeError::new(format!(
            "full_attention q norm weight shape {:?} does not match head_dim {}",
            weights.q_norm_weight.shape().dims(),
            dispatch.head_dim
        ))
        .into());
    }
    if weights.k_norm_weight.shape().dims() != [dispatch.head_dim] {
        return Err(RuntimeError::new(format!(
            "full_attention k norm weight shape {:?} does not match head_dim {}",
            weights.k_norm_weight.shape().dims(),
            dispatch.head_dim
        ))
        .into());
    }
    validate_full_attention_q4_projection_shapes(hidden_size, weights, dispatch)
}

fn validate_full_attention_q4_block_inputs(
    input: &Tensor<'_>,
    weights: FullAttentionQ4F32BlockWeights<'_, '_>,
    dispatch: FullAttentionQ4F32Dispatch,
) -> Result<()> {
    validate_full_attention_q4_core_inputs(input, weights.core, dispatch)?;
    ensure_f32(
        weights.post_attention_layernorm_weight,
        "full_attention post attention layernorm weight",
    )?;
    let hidden_size = input.shape().dims()[1];
    if weights.post_attention_layernorm_weight.shape().dims() != [hidden_size] {
        return Err(RuntimeError::new(format!(
            "full_attention post attention layernorm weight shape {:?} does not match hidden size {hidden_size}",
            weights.post_attention_layernorm_weight.shape().dims()
        ))
        .into());
    }
    if weights.mlp_gate_proj.in_features() != hidden_size {
        return Err(RuntimeError::new(format!(
            "full_attention mlp gate in_features {} does not match hidden size {hidden_size}",
            weights.mlp_gate_proj.in_features()
        ))
        .into());
    }
    if weights.mlp_up_proj.in_features() != hidden_size {
        return Err(RuntimeError::new(format!(
            "full_attention mlp up in_features {} does not match hidden size {hidden_size}",
            weights.mlp_up_proj.in_features()
        ))
        .into());
    }
    if weights.mlp_up_proj.out_features() != weights.mlp_gate_proj.out_features() {
        return Err(RuntimeError::new(format!(
            "full_attention mlp up out_features {} does not match gate out_features {}",
            weights.mlp_up_proj.out_features(),
            weights.mlp_gate_proj.out_features()
        ))
        .into());
    }
    if weights.mlp_down_proj.in_features() != weights.mlp_gate_proj.out_features() {
        return Err(RuntimeError::new(format!(
            "full_attention mlp down in_features {} does not match intermediate size {}",
            weights.mlp_down_proj.in_features(),
            weights.mlp_gate_proj.out_features()
        ))
        .into());
    }
    if weights.mlp_down_proj.out_features() != hidden_size {
        return Err(RuntimeError::new(format!(
            "full_attention mlp down out_features {} does not match hidden size {hidden_size}",
            weights.mlp_down_proj.out_features()
        ))
        .into());
    }
    if let Some(gate_up) = weights.mlp_gate_up_proj {
        let expected_out = weights
            .mlp_gate_proj
            .out_features()
            .checked_mul(2)
            .ok_or_else(|| RuntimeError::new("full_attention mlp gate/up feature overflow"))?;
        if gate_up.in_features() != hidden_size || gate_up.out_features() != expected_out {
            return Err(RuntimeError::new(format!(
                "full_attention mlp gate/up concat shape [{},{}] does not match expected [{expected_out},{hidden_size}]",
                gate_up.out_features(),
                gate_up.in_features()
            ))
            .into());
        }
    }
    Ok(())
}

fn validate_full_attention_q4_decode_block_inputs(
    input: &Tensor<'_>,
    weights: FullAttentionQ4F32BlockWeights<'_, '_>,
    dispatch: FullAttentionQ4F32Dispatch,
) -> Result<()> {
    validate_full_attention_q4_block_inputs(input, weights, dispatch)?;
    let input_dims = input.shape().dims();
    if input_dims[0] != 1 {
        return Err(RuntimeError::new(format!(
            "full_attention decode input shape {input_dims:?} does not match expected [1, {}]",
            input_dims[1]
        ))
        .into());
    }
    let hidden_size = input_dims[1];
    validate_qmv_fast_projection(
        "full_attention q_proj",
        weights.core.q_proj,
        hidden_size,
        dispatch.num_attention_heads * 2 * dispatch.head_dim,
    )?;
    validate_qmv_fast_projection(
        "full_attention k_proj",
        weights.core.k_proj,
        hidden_size,
        dispatch.num_key_value_heads * dispatch.head_dim,
    )?;
    validate_qmv_fast_projection(
        "full_attention v_proj",
        weights.core.v_proj,
        hidden_size,
        dispatch.num_key_value_heads * dispatch.head_dim,
    )?;
    validate_qmv_fast_projection(
        "full_attention o_proj",
        weights.core.o_proj,
        dispatch.num_attention_heads * dispatch.head_dim,
        hidden_size,
    )?;
    validate_qmv_fast_projection(
        "full_attention mlp_gate_proj",
        weights.mlp_gate_proj,
        hidden_size,
        weights.mlp_gate_proj.out_features(),
    )?;
    validate_qmv_fast_projection(
        "full_attention mlp_up_proj",
        weights.mlp_up_proj,
        hidden_size,
        weights.mlp_gate_proj.out_features(),
    )?;
    validate_qmv_fast_projection(
        "full_attention mlp_down_proj",
        weights.mlp_down_proj,
        weights.mlp_gate_proj.out_features(),
        hidden_size,
    )?;
    Ok(())
}

fn validate_full_attention_q4_decode_inputs(
    input: &Tensor<'_>,
    weights: FullAttentionQ4F32BlockWeights<'_, '_>,
    cache: &MetalF32KvCache<'_>,
    dispatch: FullAttentionQ4F32Dispatch,
) -> Result<()> {
    validate_full_attention_q4_decode_block_inputs(input, weights, dispatch)?;
    if cache.num_kv_heads() != dispatch.num_key_value_heads || cache.head_dim() != dispatch.head_dim
    {
        return Err(RuntimeError::new(format!(
            "full_attention decode cache shape [kv_heads={}, head_dim={}] does not match dispatch [kv_heads={}, head_dim={}]",
            cache.num_kv_heads(),
            cache.head_dim(),
            dispatch.num_key_value_heads,
            dispatch.head_dim
        ))
        .into());
    }
    cache.append_destination_element_offset(1)?;
    Ok(())
}

fn validate_full_attention_q4_decode_scratch(
    input: &Tensor<'_>,
    scratch: &FullAttentionQ4F32DecodeScratch<'_>,
    weights: FullAttentionQ4F32BlockWeights<'_, '_>,
    dispatch: FullAttentionQ4F32Dispatch,
) -> Result<()> {
    let hidden_size = input.shape().dims()[1];
    let intermediate_size = weights.mlp_gate_proj.out_features();
    let q_rows = dispatch.num_attention_heads;
    let kv_rows = dispatch.num_key_value_heads;
    for (name, tensor, expected_shape) in [
        (
            "full decode attention_input",
            &scratch.attention_input,
            vec![1, hidden_size],
        ),
        (
            "full decode q_and_gate",
            &scratch.q_and_gate,
            vec![1, weights.core.q_proj.out_features()],
        ),
        (
            "full decode k_raw",
            &scratch.k_raw_flat,
            vec![kv_rows, dispatch.head_dim],
        ),
        (
            "full decode v",
            &scratch.v_flat,
            vec![kv_rows, dispatch.head_dim],
        ),
        (
            "full decode q_raw",
            &scratch.q_raw,
            vec![q_rows, dispatch.head_dim],
        ),
        (
            "full decode q_gate",
            &scratch.q_gate,
            vec![q_rows, dispatch.head_dim],
        ),
        (
            "full decode q_rope",
            &scratch.q_rope,
            vec![q_rows, dispatch.head_dim],
        ),
        (
            "full decode k_rope",
            &scratch.k_rope,
            vec![kv_rows, dispatch.head_dim],
        ),
        (
            "full decode context",
            &scratch.context,
            vec![q_rows, dispatch.head_dim],
        ),
        (
            "full decode gated_context",
            &scratch.gated_context,
            vec![q_rows, dispatch.head_dim],
        ),
        (
            "full decode attention_residual",
            &scratch.attention_residual,
            vec![1, hidden_size],
        ),
        (
            "full decode mlp_input",
            &scratch.mlp_input,
            vec![1, hidden_size],
        ),
        (
            "full decode mlp_gate",
            &scratch.mlp_gate,
            vec![1, intermediate_size],
        ),
        (
            "full decode mlp_up",
            &scratch.mlp_up,
            vec![1, intermediate_size],
        ),
        (
            "full decode mlp_activated",
            &scratch.mlp_activated,
            vec![1, intermediate_size],
        ),
        (
            "full decode block_output",
            &scratch.block_output,
            vec![1, hidden_size],
        ),
    ] {
        ensure_f32(tensor, name)?;
        if tensor.shape().dims() != expected_shape {
            return Err(RuntimeError::new(format!(
                "{name} shape {:?} does not match expected {expected_shape:?}",
                tensor.shape().dims()
            ))
            .into());
        }
    }
    Ok(())
}

fn validate_full_attention_q4_scratch(
    input: &Tensor<'_>,
    scratch: &FullAttentionQ4F32Scratch<'_>,
    dispatch: FullAttentionQ4F32Dispatch,
    intermediate_size: Option<usize>,
) -> Result<()> {
    let input_dims = input.shape().dims();
    let seq_len = input_dims[0];
    let hidden_size = input_dims[1];
    let q_rows = seq_len
        .checked_mul(dispatch.num_attention_heads)
        .ok_or_else(|| RuntimeError::new("full_attention scratch q row count overflow"))?;
    let kv_rows = seq_len
        .checked_mul(dispatch.num_key_value_heads)
        .ok_or_else(|| RuntimeError::new("full_attention scratch kv row count overflow"))?;
    let hidden_elements = seq_len
        .checked_mul(hidden_size)
        .ok_or_else(|| RuntimeError::new("full_attention scratch hidden element overflow"))?;
    let attention_elements = q_rows
        .checked_mul(dispatch.head_dim)
        .ok_or_else(|| RuntimeError::new("full_attention scratch attention element overflow"))?;
    let kv_attention_elements = kv_rows
        .checked_mul(dispatch.head_dim)
        .ok_or_else(|| RuntimeError::new("full_attention scratch kv attention element overflow"))?;
    validate_full_attention_scratch_tensor(
        &scratch.attention_input,
        "attention_input",
        &[seq_len, hidden_size],
    )?;
    validate_full_attention_scratch_f16_buffer(
        &scratch.attention_input_f16,
        "attention_input_f16",
        hidden_elements,
    )?;
    let q_features = dispatch
        .num_attention_heads
        .checked_mul(2)
        .and_then(|value| value.checked_mul(dispatch.head_dim))
        .ok_or_else(|| RuntimeError::new("full_attention scratch q feature overflow"))?;
    let kv_features = dispatch
        .num_key_value_heads
        .checked_mul(dispatch.head_dim)
        .ok_or_else(|| RuntimeError::new("full_attention scratch kv feature overflow"))?;
    let qkv_features = kv_features
        .checked_mul(2)
        .and_then(|value| value.checked_add(q_features))
        .ok_or_else(|| RuntimeError::new("full_attention scratch qkv feature overflow"))?;
    validate_full_attention_scratch_tensor(
        &scratch.qkv_concat,
        "qkv_concat",
        &[seq_len, qkv_features],
    )?;
    validate_full_attention_scratch_tensor(
        &scratch.q_and_gate,
        "q_and_gate",
        &[
            seq_len,
            dispatch.num_attention_heads * 2 * dispatch.head_dim,
        ],
    )?;
    validate_full_attention_scratch_tensor(
        &scratch.k_raw_flat,
        "k_raw",
        &[kv_rows, dispatch.head_dim],
    )?;
    validate_full_attention_scratch_tensor(&scratch.v_flat, "v", &[kv_rows, dispatch.head_dim])?;
    for (name, tensor) in [
        ("q_raw", &scratch.q_raw),
        ("q_gate", &scratch.q_gate),
        ("q_rope", &scratch.q_rope),
        ("context", &scratch.context),
        ("gated_context", &scratch.gated_context),
    ] {
        validate_full_attention_scratch_tensor(tensor, name, &[q_rows, dispatch.head_dim])?;
    }
    validate_full_attention_scratch_tensor(
        &scratch.k_rope,
        "k_rope",
        &[kv_rows, dispatch.head_dim],
    )?;
    validate_full_attention_scratch_f16_buffer(
        &scratch.q_rope_f16,
        "q_rope_f16",
        attention_elements,
    )?;
    validate_full_attention_scratch_f16_buffer(
        &scratch.k_rope_f16,
        "k_rope_f16",
        kv_attention_elements,
    )?;
    validate_full_attention_scratch_f16_buffer(
        &scratch.v_flat_f16,
        "v_flat_f16",
        kv_attention_elements,
    )?;
    validate_full_attention_scratch_f16_buffer(
        &scratch.gated_context_f16,
        "gated_context_f16",
        attention_elements,
    )?;
    for (name, tensor) in [
        ("attention_residual", &scratch.attention_residual),
        ("mlp_input", &scratch.mlp_input),
        ("block_output", &scratch.block_output),
    ] {
        validate_full_attention_scratch_tensor(tensor, name, &[seq_len, hidden_size])?;
    }
    validate_full_attention_scratch_f16_buffer(
        &scratch.mlp_input_f16,
        "mlp_input_f16",
        hidden_elements,
    )?;
    if let Some(intermediate_size) = intermediate_size {
        let intermediate_elements = seq_len.checked_mul(intermediate_size).ok_or_else(|| {
            RuntimeError::new("full_attention scratch intermediate element overflow")
        })?;
        validate_full_attention_scratch_tensor(
            &scratch.mlp_gate_up,
            "mlp_gate_up",
            &[
                seq_len,
                intermediate_size.checked_mul(2).ok_or_else(|| {
                    RuntimeError::new("full_attention scratch gate/up feature overflow")
                })?,
            ],
        )?;
        validate_full_attention_scratch_f16_buffer(
            &scratch.mlp_activated_f16,
            "mlp_activated_f16",
            intermediate_elements,
        )?;
        validate_full_attention_scratch_tensor(
            &scratch.mlp_activated,
            "mlp_activated",
            &[seq_len, intermediate_size],
        )?;
        for (name, tensor) in [
            ("mlp_gate", scratch.mlp_gate.as_ref()),
            ("mlp_up", scratch.mlp_up.as_ref()),
        ] {
            let Some(tensor) = tensor else {
                continue;
            };
            validate_full_attention_scratch_tensor(tensor, name, &[seq_len, intermediate_size])?;
        }
    }
    Ok(())
}

fn validate_full_attention_scratch_f16_buffer(
    buffer: &MetalBuffer<'_>,
    name: &str,
    elements: usize,
) -> Result<()> {
    let expected = f16_byte_len(elements, name)?;
    if buffer.byte_len() != expected {
        return Err(RuntimeError::new(format!(
            "full_attention scratch {name} byte length {} does not match expected {expected}",
            buffer.byte_len()
        ))
        .into());
    }
    Ok(())
}

fn validate_full_attention_scratch_tensor(
    tensor: &Tensor<'_>,
    name: &str,
    expected: &[usize],
) -> Result<()> {
    ensure_f32(tensor, name)?;
    if tensor.shape().dims() != expected {
        return Err(RuntimeError::new(format!(
            "full_attention scratch {name} shape {:?} does not match expected {expected:?}",
            tensor.shape().dims()
        ))
        .into());
    }
    Ok(())
}

fn validate_full_attention_q4_dispatch(dispatch: FullAttentionQ4F32Dispatch) -> Result<()> {
    if dispatch.num_attention_heads == 0
        || dispatch.num_key_value_heads == 0
        || dispatch.head_dim == 0
        || dispatch.rotary_dim == 0
    {
        return Err(RuntimeError::new("full_attention dispatch dimensions must be > 0").into());
    }
    if dispatch.rotary_dim > dispatch.head_dim || !dispatch.rotary_dim.is_multiple_of(2) {
        return Err(RuntimeError::new(format!(
            "full_attention rotary_dim {} must be even and <= head_dim {}",
            dispatch.rotary_dim, dispatch.head_dim
        ))
        .into());
    }
    if !dispatch.rope_theta.is_finite() || dispatch.rope_theta <= 0.0 {
        return Err(RuntimeError::new("full_attention rope_theta must be finite and > 0").into());
    }
    if !dispatch.rms_norm_epsilon.is_finite() || dispatch.rms_norm_epsilon <= 0.0 {
        return Err(
            RuntimeError::new("full_attention rms_norm_epsilon must be finite and > 0").into(),
        );
    }
    Ok(())
}

fn validate_full_attention_q4_projection_shapes(
    hidden_size: usize,
    weights: FullAttentionQ4F32CoreWeights<'_, '_>,
    dispatch: FullAttentionQ4F32Dispatch,
) -> Result<()> {
    let q_features = dispatch
        .num_attention_heads
        .checked_mul(2)
        .and_then(|value| value.checked_mul(dispatch.head_dim))
        .ok_or_else(|| RuntimeError::new("full_attention q projection feature overflow"))?;
    let kv_features = dispatch
        .num_key_value_heads
        .checked_mul(dispatch.head_dim)
        .ok_or_else(|| RuntimeError::new("full_attention kv projection feature overflow"))?;
    let attention_features = dispatch
        .num_attention_heads
        .checked_mul(dispatch.head_dim)
        .ok_or_else(|| RuntimeError::new("full_attention attention feature overflow"))?;
    if weights.q_proj.in_features() != hidden_size || weights.q_proj.out_features() != q_features {
        return Err(RuntimeError::new(format!(
            "full_attention q_proj shape [{},{}] does not match expected [{q_features},{hidden_size}]",
            weights.q_proj.out_features(),
            weights.q_proj.in_features()
        ))
        .into());
    }
    if weights.k_proj.in_features() != hidden_size || weights.k_proj.out_features() != kv_features {
        return Err(RuntimeError::new(format!(
            "full_attention k_proj shape [{},{}] does not match expected [{kv_features},{hidden_size}]",
            weights.k_proj.out_features(),
            weights.k_proj.in_features()
        ))
        .into());
    }
    if weights.v_proj.in_features() != hidden_size || weights.v_proj.out_features() != kv_features {
        return Err(RuntimeError::new(format!(
            "full_attention v_proj shape [{},{}] does not match expected [{kv_features},{hidden_size}]",
            weights.v_proj.out_features(),
            weights.v_proj.in_features()
        ))
        .into());
    }
    if let Some(qkv) = weights.qkv_proj {
        let expected_qkv_features = q_features
            .checked_add(kv_features)
            .and_then(|value| value.checked_add(kv_features))
            .ok_or_else(|| RuntimeError::new("full_attention qkv concat feature overflow"))?;
        if qkv.in_features() != hidden_size || qkv.out_features() != expected_qkv_features {
            return Err(RuntimeError::new(format!(
                "full_attention qkv concat shape [{},{}] does not match expected [{expected_qkv_features},{hidden_size}]",
                qkv.out_features(),
                qkv.in_features()
            ))
            .into());
        }
    }
    if weights.o_proj.in_features() != attention_features
        || weights.o_proj.out_features() != hidden_size
    {
        return Err(RuntimeError::new(format!(
            "full_attention o_proj shape [{},{}] does not match expected [{hidden_size},{attention_features}]",
            weights.o_proj.out_features(),
            weights.o_proj.in_features()
        ))
        .into());
    }
    Ok(())
}

fn validate_split_qkv_dims(
    input_features: usize,
    seq_len: usize,
    num_key_heads: usize,
    num_value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    op: &str,
) -> Result<()> {
    if seq_len == 0
        || num_key_heads == 0
        || num_value_heads == 0
        || key_head_dim == 0
        || value_head_dim == 0
    {
        return Err(RuntimeError::new(format!("{op} dimensions must be > 0")).into());
    }
    let key_features = num_key_heads
        .checked_mul(key_head_dim)
        .ok_or_else(|| RuntimeError::new(format!("{op} key feature count overflow")))?;
    let value_features = num_value_heads
        .checked_mul(value_head_dim)
        .ok_or_else(|| RuntimeError::new(format!("{op} value feature count overflow")))?;
    let expected_features = key_features
        .checked_mul(2)
        .and_then(|value| value.checked_add(value_features))
        .ok_or_else(|| RuntimeError::new(format!("{op} qkv feature count overflow")))?;
    if input_features != expected_features {
        return Err(RuntimeError::new(format!(
            "{op} input features {input_features} do not match expected {expected_features}"
        ))
        .into());
    }
    Ok(())
}

fn validate_decode_conv1d_inputs(
    current: &Tensor<'_>,
    history: &Tensor<'_>,
    weight: &Tensor<'_>,
    history_len: usize,
) -> Result<(usize, usize)> {
    ensure_f32(current, "linear_attention_decode_conv1d current")?;
    ensure_f32(history, "linear_attention_decode_conv1d history")?;
    ensure_f32(weight, "linear_attention_decode_conv1d weight")?;
    let current_dims = current.shape().dims();
    let history_dims = history.shape().dims();
    let weight_dims = weight.shape().dims();
    if current_dims.len() != 2 || current_dims[0] != 1 {
        return Err(RuntimeError::new(format!(
            "linear_attention_decode_conv1d current shape {current_dims:?} must be [1, channels]"
        ))
        .into());
    }
    if history_dims.len() != 2 {
        return Err(RuntimeError::new(format!(
            "linear_attention_decode_conv1d history must have rank 2, got {history_dims:?}"
        ))
        .into());
    }
    if weight_dims.len() != 3 {
        return Err(RuntimeError::new(format!(
            "linear_attention_decode_conv1d weight must have rank 3, got {weight_dims:?}"
        ))
        .into());
    }
    let channels = current_dims[1];
    let history_capacity = history_dims[0];
    let kernel_dim = weight_dims[1];
    if channels == 0 || kernel_dim == 0 {
        return Err(RuntimeError::new(
            "linear_attention_decode_conv1d channels and kernel_dim must be > 0",
        )
        .into());
    }
    if history_dims[1] != channels || weight_dims != [channels, kernel_dim, 1] {
        return Err(RuntimeError::new(format!(
            "linear_attention_decode_conv1d shapes current={current_dims:?} history={history_dims:?} weight={weight_dims:?} are inconsistent"
        ))
        .into());
    }
    if history_capacity + 1 != kernel_dim {
        return Err(RuntimeError::new(format!(
            "linear_attention_decode_conv1d history capacity {history_capacity} must equal kernel_dim - 1 ({})",
            kernel_dim - 1
        ))
        .into());
    }
    if history_len > history_capacity {
        return Err(RuntimeError::new(format!(
            "linear_attention_decode_conv1d history_len {history_len} exceeds capacity {history_capacity}"
        ))
        .into());
    }
    Ok((channels, kernel_dim))
}

fn validate_gated_delta_inputs(
    inputs: GatedDeltaF32Inputs<'_, '_>,
    dispatch: GatedDeltaF32Dispatch,
) -> Result<()> {
    ensure_f32(inputs.q, "gated_delta q")?;
    ensure_f32(inputs.k, "gated_delta k")?;
    ensure_f32(inputs.v, "gated_delta v")?;
    ensure_f32(inputs.a, "gated_delta a")?;
    ensure_f32(inputs.b, "gated_delta b")?;
    ensure_f32(inputs.a_log, "gated_delta a_log")?;
    ensure_f32(inputs.dt_bias, "gated_delta dt_bias")?;
    if dispatch.seq_len == 0
        || dispatch.num_key_heads == 0
        || dispatch.num_value_heads == 0
        || dispatch.key_head_dim == 0
        || dispatch.value_head_dim == 0
    {
        return Err(RuntimeError::new("gated_delta dimensions must be > 0").into());
    }
    if !dispatch
        .num_value_heads
        .is_multiple_of(dispatch.num_key_heads)
    {
        return Err(RuntimeError::new(format!(
            "gated_delta num_value_heads {} must be divisible by num_key_heads {}",
            dispatch.num_value_heads, dispatch.num_key_heads
        ))
        .into());
    }
    if dispatch.key_head_dim > MAX_GATED_DELTA_KEY_HEAD_DIM {
        return Err(RuntimeError::new(format!(
            "gated_delta key_head_dim {} exceeds max {MAX_GATED_DELTA_KEY_HEAD_DIM}",
            dispatch.key_head_dim
        ))
        .into());
    }
    let key_rows = dispatch
        .seq_len
        .checked_mul(dispatch.num_key_heads)
        .ok_or_else(|| RuntimeError::new("gated_delta key row count overflow"))?;
    let value_rows = dispatch
        .seq_len
        .checked_mul(dispatch.num_value_heads)
        .ok_or_else(|| RuntimeError::new("gated_delta value row count overflow"))?;
    if inputs.q.shape().dims() != [key_rows, dispatch.key_head_dim] {
        return Err(RuntimeError::new(format!(
            "gated_delta q shape {:?} does not match expected [{key_rows}, {}]",
            inputs.q.shape().dims(),
            dispatch.key_head_dim
        ))
        .into());
    }
    if inputs.k.shape().dims() != [key_rows, dispatch.key_head_dim] {
        return Err(RuntimeError::new(format!(
            "gated_delta k shape {:?} does not match expected [{key_rows}, {}]",
            inputs.k.shape().dims(),
            dispatch.key_head_dim
        ))
        .into());
    }
    if inputs.v.shape().dims() != [value_rows, dispatch.value_head_dim] {
        return Err(RuntimeError::new(format!(
            "gated_delta v shape {:?} does not match expected [{value_rows}, {}]",
            inputs.v.shape().dims(),
            dispatch.value_head_dim
        ))
        .into());
    }
    if inputs.a.shape().dims() != [dispatch.seq_len, dispatch.num_value_heads] {
        return Err(RuntimeError::new(format!(
            "gated_delta a shape {:?} does not match expected [{}, {}]",
            inputs.a.shape().dims(),
            dispatch.seq_len,
            dispatch.num_value_heads
        ))
        .into());
    }
    if inputs.b.shape().dims() != [dispatch.seq_len, dispatch.num_value_heads] {
        return Err(RuntimeError::new(format!(
            "gated_delta b shape {:?} does not match expected [{}, {}]",
            inputs.b.shape().dims(),
            dispatch.seq_len,
            dispatch.num_value_heads
        ))
        .into());
    }
    if inputs.a_log.shape().dims() != [dispatch.num_value_heads] {
        return Err(RuntimeError::new(format!(
            "gated_delta a_log shape {:?} does not match expected [{}]",
            inputs.a_log.shape().dims(),
            dispatch.num_value_heads
        ))
        .into());
    }
    if inputs.dt_bias.shape().dims() != [dispatch.num_value_heads] {
        return Err(RuntimeError::new(format!(
            "gated_delta dt_bias shape {:?} does not match expected [{}]",
            inputs.dt_bias.shape().dims(),
            dispatch.num_value_heads
        ))
        .into());
    }
    Ok(())
}

fn validate_gated_delta_with_state_inputs(
    inputs: GatedDeltaWithStateF32Inputs<'_, '_>,
    dispatch: GatedDeltaF32Dispatch,
) -> Result<()> {
    validate_gated_delta_inputs(
        GatedDeltaF32Inputs {
            q: inputs.q,
            k: inputs.k,
            v: inputs.v,
            a: inputs.a,
            b: inputs.b,
            a_log: inputs.a_log,
            dt_bias: inputs.dt_bias,
        },
        dispatch,
    )?;
    ensure_f32(inputs.state, "gated_delta_with_state state")?;
    let state_rows = dispatch
        .num_value_heads
        .checked_mul(dispatch.value_head_dim)
        .ok_or_else(|| RuntimeError::new("gated_delta_with_state state row count overflow"))?;
    if inputs.state.shape().dims() != [state_rows, dispatch.key_head_dim] {
        return Err(RuntimeError::new(format!(
            "gated_delta_with_state state shape {:?} does not match expected [{state_rows}, {}]",
            inputs.state.shape().dims(),
            dispatch.key_head_dim
        ))
        .into());
    }
    Ok(())
}

fn validate_gated_delta_step_inputs(
    inputs: GatedDeltaStepF32Inputs<'_, '_>,
    dispatch: GatedDeltaStepF32Dispatch,
) -> Result<()> {
    ensure_f32(inputs.q, "gated_delta_step q")?;
    ensure_f32(inputs.k, "gated_delta_step k")?;
    ensure_f32(inputs.v, "gated_delta_step v")?;
    ensure_f32(inputs.a, "gated_delta_step a")?;
    ensure_f32(inputs.b, "gated_delta_step b")?;
    ensure_f32(inputs.a_log, "gated_delta_step a_log")?;
    ensure_f32(inputs.dt_bias, "gated_delta_step dt_bias")?;
    ensure_f32(inputs.state, "gated_delta_step state")?;
    if dispatch.num_key_heads == 0
        || dispatch.num_value_heads == 0
        || dispatch.key_head_dim == 0
        || dispatch.value_head_dim == 0
    {
        return Err(RuntimeError::new("gated_delta_step dimensions must be > 0").into());
    }
    if !dispatch
        .num_value_heads
        .is_multiple_of(dispatch.num_key_heads)
    {
        return Err(RuntimeError::new(format!(
            "gated_delta_step num_value_heads {} must be divisible by num_key_heads {}",
            dispatch.num_value_heads, dispatch.num_key_heads
        ))
        .into());
    }
    if dispatch.key_head_dim > MAX_GATED_DELTA_KEY_HEAD_DIM {
        return Err(RuntimeError::new(format!(
            "gated_delta_step key_head_dim {} exceeds max {MAX_GATED_DELTA_KEY_HEAD_DIM}",
            dispatch.key_head_dim
        ))
        .into());
    }
    if inputs.q.shape().dims() != [dispatch.num_key_heads, dispatch.key_head_dim] {
        return Err(RuntimeError::new(format!(
            "gated_delta_step q shape {:?} does not match expected [{}, {}]",
            inputs.q.shape().dims(),
            dispatch.num_key_heads,
            dispatch.key_head_dim
        ))
        .into());
    }
    if inputs.k.shape().dims() != [dispatch.num_key_heads, dispatch.key_head_dim] {
        return Err(RuntimeError::new(format!(
            "gated_delta_step k shape {:?} does not match expected [{}, {}]",
            inputs.k.shape().dims(),
            dispatch.num_key_heads,
            dispatch.key_head_dim
        ))
        .into());
    }
    if inputs.v.shape().dims() != [dispatch.num_value_heads, dispatch.value_head_dim] {
        return Err(RuntimeError::new(format!(
            "gated_delta_step v shape {:?} does not match expected [{}, {}]",
            inputs.v.shape().dims(),
            dispatch.num_value_heads,
            dispatch.value_head_dim
        ))
        .into());
    }
    if inputs.a.shape().dims() != [1, dispatch.num_value_heads] {
        return Err(RuntimeError::new(format!(
            "gated_delta_step a shape {:?} does not match expected [1, {}]",
            inputs.a.shape().dims(),
            dispatch.num_value_heads
        ))
        .into());
    }
    if inputs.b.shape().dims() != [1, dispatch.num_value_heads] {
        return Err(RuntimeError::new(format!(
            "gated_delta_step b shape {:?} does not match expected [1, {}]",
            inputs.b.shape().dims(),
            dispatch.num_value_heads
        ))
        .into());
    }
    if inputs.a_log.shape().dims() != [dispatch.num_value_heads] {
        return Err(RuntimeError::new(format!(
            "gated_delta_step a_log shape {:?} does not match expected [{}]",
            inputs.a_log.shape().dims(),
            dispatch.num_value_heads
        ))
        .into());
    }
    if inputs.dt_bias.shape().dims() != [dispatch.num_value_heads] {
        return Err(RuntimeError::new(format!(
            "gated_delta_step dt_bias shape {:?} does not match expected [{}]",
            inputs.dt_bias.shape().dims(),
            dispatch.num_value_heads
        ))
        .into());
    }
    let state_rows = dispatch
        .num_value_heads
        .checked_mul(dispatch.value_head_dim)
        .ok_or_else(|| RuntimeError::new("gated_delta_step state row count overflow"))?;
    if inputs.state.shape().dims() != [state_rows, dispatch.key_head_dim] {
        return Err(RuntimeError::new(format!(
            "gated_delta_step state shape {:?} does not match expected [{state_rows}, {}]",
            inputs.state.shape().dims(),
            dispatch.key_head_dim
        ))
        .into());
    }
    Ok(())
}

fn validate_rope_inputs(
    input: &Tensor<'_>,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
) -> Result<()> {
    ensure_f32(input, "rope input")?;
    if seq_len == 0 || num_heads == 0 || head_dim == 0 {
        return Err(RuntimeError::new("rope seq_len, num_heads, and head_dim must be > 0").into());
    }
    if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
        return Err(RuntimeError::new(format!(
            "rope rotary_dim {rotary_dim} must be even and in 1..={head_dim}"
        ))
        .into());
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(RuntimeError::new(format!("rope theta {theta} must be finite and > 0")).into());
    }
    let rows = seq_len
        .checked_mul(num_heads)
        .ok_or_else(|| RuntimeError::new("rope row count overflow"))?;
    if input.shape().dims() != [rows, head_dim] {
        return Err(RuntimeError::new(format!(
            "rope input shape {:?} does not match expected [{rows}, {head_dim}]",
            input.shape().dims()
        ))
        .into());
    }
    Ok(())
}

fn validate_qk_rms_norm_rope_inputs(
    q_input: &Tensor<'_>,
    k_input: &Tensor<'_>,
    q_weight: &Tensor<'_>,
    k_weight: &Tensor<'_>,
    dispatch: QkRmsNormRopeF32Dispatch,
) -> Result<()> {
    validate_rope_inputs(
        q_input,
        dispatch.seq_len,
        dispatch.num_attention_heads,
        dispatch.head_dim,
        dispatch.rotary_dim,
        dispatch.theta,
    )?;
    validate_rope_inputs(
        k_input,
        dispatch.seq_len,
        dispatch.num_key_value_heads,
        dispatch.head_dim,
        dispatch.rotary_dim,
        dispatch.theta,
    )?;
    ensure_f32(q_weight, "qk_rms_norm_rope q weight")?;
    ensure_f32(k_weight, "qk_rms_norm_rope k weight")?;
    if q_weight.shape().dims() != [dispatch.head_dim] {
        return Err(RuntimeError::new(format!(
            "qk_rms_norm_rope q weight shape {:?} does not match head_dim {}",
            q_weight.shape().dims(),
            dispatch.head_dim
        ))
        .into());
    }
    if k_weight.shape().dims() != [dispatch.head_dim] {
        return Err(RuntimeError::new(format!(
            "qk_rms_norm_rope k weight shape {:?} does not match head_dim {}",
            k_weight.shape().dims(),
            dispatch.head_dim
        ))
        .into());
    }
    if !dispatch.epsilon.is_finite() || dispatch.epsilon < 0.0 {
        return Err(RuntimeError::new(format!(
            "qk_rms_norm_rope epsilon {} must be finite and >= 0",
            dispatch.epsilon
        ))
        .into());
    }
    Ok(())
}

fn validate_causal_attention_inputs(
    q: &Tensor<'_>,
    k: &Tensor<'_>,
    v: &Tensor<'_>,
    dispatch: CausalAttentionF32Dispatch,
) -> Result<()> {
    ensure_f32(q, "causal_attention q")?;
    ensure_f32(k, "causal_attention k")?;
    ensure_f32(v, "causal_attention v")?;
    let CausalAttentionF32Dispatch {
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
    } = dispatch;
    if seq_len == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(RuntimeError::new(
            "causal_attention seq_len, num_heads, num_kv_heads, and head_dim must be > 0",
        )
        .into());
    }
    if !num_heads.is_multiple_of(num_kv_heads) {
        return Err(RuntimeError::new(format!(
            "causal_attention num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}"
        ))
        .into());
    }
    let q_rows = seq_len
        .checked_mul(num_heads)
        .ok_or_else(|| RuntimeError::new("causal_attention q row count overflow"))?;
    let kv_rows = seq_len
        .checked_mul(num_kv_heads)
        .ok_or_else(|| RuntimeError::new("causal_attention kv row count overflow"))?;
    if q.shape().dims() != [q_rows, head_dim] {
        return Err(RuntimeError::new(format!(
            "causal_attention q shape {:?} does not match expected [{q_rows}, {head_dim}]",
            q.shape().dims()
        ))
        .into());
    }
    if k.shape().dims() != [kv_rows, head_dim] {
        return Err(RuntimeError::new(format!(
            "causal_attention k shape {:?} does not match expected [{kv_rows}, {head_dim}]",
            k.shape().dims()
        ))
        .into());
    }
    if v.shape().dims() != [kv_rows, head_dim] {
        return Err(RuntimeError::new(format!(
            "causal_attention v shape {:?} does not match expected [{kv_rows}, {head_dim}]",
            v.shape().dims()
        ))
        .into());
    }
    Ok(())
}

fn validate_decode_attention_inputs(
    q: &Tensor<'_>,
    k: &Tensor<'_>,
    v: &Tensor<'_>,
    dispatch: DecodeAttentionF32Dispatch,
) -> Result<()> {
    ensure_f32(q, "decode_attention q")?;
    ensure_f32(k, "decode_attention k")?;
    ensure_f32(v, "decode_attention v")?;
    let DecodeAttentionF32Dispatch {
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
    } = dispatch;
    if kv_len == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(RuntimeError::new(
            "decode_attention kv_len, num_heads, num_kv_heads, and head_dim must be > 0",
        )
        .into());
    }
    if !num_heads.is_multiple_of(num_kv_heads) {
        return Err(RuntimeError::new(format!(
            "decode_attention num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}"
        ))
        .into());
    }
    let kv_rows = kv_len
        .checked_mul(num_kv_heads)
        .ok_or_else(|| RuntimeError::new("decode_attention kv row count overflow"))?;
    if q.shape().dims() != [num_heads, head_dim] {
        return Err(RuntimeError::new(format!(
            "decode_attention q shape {:?} does not match expected [{num_heads}, {head_dim}]",
            q.shape().dims()
        ))
        .into());
    }
    if k.shape().dims() != [kv_rows, head_dim] {
        return Err(RuntimeError::new(format!(
            "decode_attention k shape {:?} does not match expected [{kv_rows}, {head_dim}]",
            k.shape().dims()
        ))
        .into());
    }
    if v.shape().dims() != [kv_rows, head_dim] {
        return Err(RuntimeError::new(format!(
            "decode_attention v shape {:?} does not match expected [{kv_rows}, {head_dim}]",
            v.shape().dims()
        ))
        .into());
    }
    Ok(())
}

fn validate_kv_cache_append_inputs(
    cache: &MetalF32KvCache<'_>,
    k: &Tensor<'_>,
    v: &Tensor<'_>,
) -> Result<usize> {
    ensure_f32(k, "KV cache append k")?;
    ensure_f32(v, "KV cache append v")?;
    let expected_tail = cache.head_dim();
    let k_dims = k.shape().dims();
    let v_dims = v.shape().dims();
    if k_dims.len() != 2 {
        return Err(RuntimeError::new(format!(
            "KV cache append k must have rank 2, got shape {k_dims:?}"
        ))
        .into());
    }
    if v_dims != k_dims {
        return Err(RuntimeError::new(format!(
            "KV cache append v shape {v_dims:?} must match k shape {k_dims:?}"
        ))
        .into());
    }
    if k_dims[1] != expected_tail {
        return Err(RuntimeError::new(format!(
            "KV cache append head_dim {} does not match cache head_dim {expected_tail}",
            k_dims[1]
        ))
        .into());
    }
    if !k_dims[0].is_multiple_of(cache.num_kv_heads()) {
        return Err(RuntimeError::new(format!(
            "KV cache append row count {} is not divisible by num_kv_heads {}",
            k_dims[0],
            cache.num_kv_heads()
        ))
        .into());
    }
    let token_count = k_dims[0] / cache.num_kv_heads();
    cache.append_destination_element_offset(token_count)?;
    Ok(token_count)
}

fn validate_cached_decode_attention_inputs(
    q: &Tensor<'_>,
    cache: &MetalF32KvCache<'_>,
    num_heads: usize,
) -> Result<()> {
    ensure_f32(q, "cached decode_attention q")?;
    if cache.seq_len() == 0 {
        return Err(RuntimeError::new("cached decode_attention cache seq_len must be > 0").into());
    }
    if num_heads == 0 {
        return Err(RuntimeError::new("cached decode_attention num_heads must be > 0").into());
    }
    if !num_heads.is_multiple_of(cache.num_kv_heads()) {
        return Err(RuntimeError::new(format!(
            "cached decode_attention num_heads {num_heads} must be divisible by num_kv_heads {}",
            cache.num_kv_heads()
        ))
        .into());
    }
    if q.shape().dims() != [num_heads, cache.head_dim()] {
        return Err(RuntimeError::new(format!(
            "cached decode_attention q shape {:?} does not match expected [{num_heads}, {}]",
            q.shape().dims(),
            cache.head_dim()
        ))
        .into());
    }
    Ok(())
}

fn validate_same_f32_shape(left: &Tensor<'_>, right: &Tensor<'_>, op: &str) -> Result<()> {
    ensure_f32(left, op)?;
    ensure_f32(right, op)?;
    if left.shape() != right.shape() {
        return Err(RuntimeError::new(format!(
            "{op} elementwise shape {:?} does not match {:?}",
            left.shape().dims(),
            right.shape().dims()
        ))
        .into());
    }
    Ok(())
}
