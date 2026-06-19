//! Metal backend.

mod buffer;
mod command;
mod q4;
mod sys;

use std::ptr::NonNull;

use crate::dtype::DType;
use crate::error::RuntimeError;
use crate::quant::Q4AffineMatrix;
use crate::tensor::{Shape, Tensor};
use crate::Result;

pub use buffer::MetalBuffer;
pub use command::{CommandBatch, LinearF32Dispatch, LinearQ4F32Dispatch, SplitQGateF32Dispatch};
pub use q4::MetalQ4AffineMatrix;

const SMOKE_SOURCE: &str = include_str!("native/smoke.metal");
pub(super) const ERROR_BUFFER_LEN: usize = 1024;

/// Safe owner for the native Metal runtime.
pub struct MetalRuntime {
    raw: NonNull<sys::IsMetalRuntime>,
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

    /// Upload a q4 affine matrix to Metal buffers.
    pub fn upload_q4_affine(&self, weight: &Q4AffineMatrix) -> Result<MetalQ4AffineMatrix<'_>> {
        MetalQ4AffineMatrix::upload(self, weight)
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
        let rows = input.element_count() / hidden;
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
