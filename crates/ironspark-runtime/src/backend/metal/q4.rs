//! Metal-resident q4 weight wrappers.

use crate::backend::metal::{MetalBuffer, MetalRuntime};
use crate::quant::Q4AffineMatrix;
use crate::Result;

/// Group-wise affine q4 matrix uploaded to Metal buffers.
pub struct MetalQ4AffineMatrix<'rt> {
    packed_values: MetalBuffer<'rt>,
    scales: MetalBuffer<'rt>,
    biases: MetalBuffer<'rt>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    groups_per_row: usize,
}

impl<'rt> MetalQ4AffineMatrix<'rt> {
    pub(super) fn upload(runtime: &'rt MetalRuntime, weight: &Q4AffineMatrix) -> Result<Self> {
        Ok(Self {
            packed_values: MetalBuffer::from_bytes(runtime, weight.packed_values())?,
            scales: MetalBuffer::from_f32_slice(runtime, weight.scales())?,
            biases: MetalBuffer::from_f32_slice(runtime, weight.biases())?,
            out_features: weight.out_features(),
            in_features: weight.in_features(),
            group_size: weight.group_size(),
            groups_per_row: weight.groups_per_row(),
        })
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn group_size(&self) -> usize {
        self.group_size
    }

    pub fn groups_per_row(&self) -> usize {
        self.groups_per_row
    }

    pub(super) fn packed_values(&self) -> &MetalBuffer<'rt> {
        &self.packed_values
    }

    pub(super) fn scales(&self) -> &MetalBuffer<'rt> {
        &self.scales
    }

    pub(super) fn biases(&self) -> &MetalBuffer<'rt> {
        &self.biases
    }
}
