//! Runtime tensor boundary.

#[cfg(feature = "metal")]
use crate::backend::metal::{MetalBuffer, MetalRuntime};
use crate::dtype::DType;
use crate::error::RuntimeError;
use crate::Result;

/// Runtime device that owns a tensor buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Device {
    Metal,
}

/// Dense row-major tensor shape.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self { dims: dims.into() }
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub(crate) fn checked_element_count(&self) -> Result<usize> {
        self.dims.iter().try_fold(1_usize, |count, dim| {
            count.checked_mul(*dim).ok_or_else(|| {
                RuntimeError::new(format!("shape element count overflow for {:?}", self.dims))
                    .into()
            })
        })
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(value: [usize; N]) -> Self {
        Self::new(value)
    }
}

impl From<Vec<usize>> for Shape {
    fn from(value: Vec<usize>) -> Self {
        Self::new(value)
    }
}

#[cfg(feature = "metal")]
impl<const N: usize> From<&[usize; N]> for Shape {
    fn from(value: &[usize; N]) -> Self {
        Self::new(value.to_vec())
    }
}

/// Dense tensor stored on the Metal backend.
#[cfg(feature = "metal")]
pub struct Tensor<'rt> {
    buffer: MetalBuffer<'rt>,
    dtype: DType,
    shape: Shape,
    element_count: usize,
    byte_len: usize,
    device: Device,
}

#[cfg(feature = "metal")]
impl std::fmt::Debug for Tensor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("element_count", &self.element_count)
            .field("byte_len", &self.byte_len)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "metal")]
impl<'rt> Tensor<'rt> {
    pub(crate) fn from_f32_slice(
        runtime: &'rt MetalRuntime,
        shape: impl Into<Shape>,
        values: &[f32],
    ) -> Result<Self> {
        let shape = shape.into();
        let element_count = shape.checked_element_count()?;
        if element_count != values.len() {
            return Err(RuntimeError::new(format!(
                "shape element count {element_count} does not match f32 value count {}",
                values.len()
            ))
            .into());
        }

        let buffer = runtime.buffer_from_f32_slice(values)?;
        Self::from_buffer(buffer, DType::F32, shape, element_count, Device::Metal)
    }

    pub(crate) fn empty_f32(runtime: &'rt MetalRuntime, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        let element_count = shape.checked_element_count()?;
        let byte_len = element_count
            .checked_mul(DType::F32.byte_size())
            .ok_or_else(|| RuntimeError::new("f32 tensor byte length overflow"))?;
        let buffer = runtime.alloc_buffer(byte_len)?;
        Self::from_buffer(buffer, DType::F32, shape, element_count, Device::Metal)
    }

    pub(crate) fn zeros_f32(runtime: &'rt MetalRuntime, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        let element_count = shape.checked_element_count()?;
        let values = vec![0.0_f32; element_count];
        Self::from_f32_slice(runtime, shape, &values)
    }

    fn from_buffer(
        buffer: MetalBuffer<'rt>,
        dtype: DType,
        shape: Shape,
        element_count: usize,
        device: Device,
    ) -> Result<Self> {
        let byte_len = element_count
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| RuntimeError::new("tensor byte length overflow"))?;
        if buffer.byte_len() != byte_len {
            return Err(RuntimeError::new(format!(
                "buffer byte length {} does not match tensor byte length {byte_len}",
                buffer.byte_len()
            ))
            .into());
        }
        Ok(Self {
            buffer,
            dtype,
            shape,
            element_count,
            byte_len,
            device,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn element_count(&self) -> usize {
        self.element_count
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn read_f32(&self) -> Result<Vec<f32>> {
        self.ensure_dtype(DType::F32, "read_f32")?;
        self.buffer.read_f32(self.element_count)
    }

    pub fn write_f32(&self, values: &[f32]) -> Result<()> {
        self.ensure_dtype(DType::F32, "write_f32")?;
        if values.len() != self.element_count {
            return Err(RuntimeError::new(format!(
                "write_f32 value count {} does not match tensor element count {}",
                values.len(),
                self.element_count
            ))
            .into());
        }
        self.buffer.write_f32(values)
    }

    pub fn reshape(mut self, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        let element_count = shape.checked_element_count()?;
        if element_count != self.element_count {
            return Err(RuntimeError::new(format!(
                "reshape element count {element_count} does not match tensor element count {}",
                self.element_count
            ))
            .into());
        }
        self.shape = shape;
        Ok(self)
    }

    pub(crate) fn metal_buffer(&self) -> &MetalBuffer<'rt> {
        &self.buffer
    }

    fn ensure_dtype(&self, expected: DType, op: &str) -> Result<()> {
        if self.dtype != expected {
            return Err(RuntimeError::new(format!(
                "{op} expected dtype {expected:?}, got {:?}",
                self.dtype
            ))
            .into());
        }
        Ok(())
    }
}
