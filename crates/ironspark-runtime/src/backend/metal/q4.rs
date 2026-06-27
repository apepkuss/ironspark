//! Metal-resident q4 weight wrappers.

use crate::backend::metal::{MetalBuffer, MetalRuntime};
use crate::quant::Q4AffineMatrix;
use crate::Result;

/// Group-wise affine q4 matrix uploaded to Metal buffers.
pub struct MetalQ4AffineMatrix<'rt> {
    packed_values: MetalBuffer<'rt>,
    scales: MetalBuffer<'rt>,
    biases: MetalBuffer<'rt>,
    f16_values: MetalBuffer<'rt>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    groups_per_row: usize,
}

/// Concatenated dequantized f16 matrix uploaded for large MPSMatrix projections.
pub struct MetalQ4F16ConcatMatrix<'rt> {
    f16_values: MetalBuffer<'rt>,
    out_features: usize,
    in_features: usize,
}

impl<'rt> MetalQ4AffineMatrix<'rt> {
    pub(super) fn upload(runtime: &'rt MetalRuntime, weight: &Q4AffineMatrix) -> Result<Self> {
        let f16_values = dequantize_f16_bytes(weight)?;
        Ok(Self {
            packed_values: MetalBuffer::from_bytes(runtime, weight.packed_values())?,
            scales: MetalBuffer::from_f32_slice(runtime, weight.scales())?,
            biases: MetalBuffer::from_f32_slice(runtime, weight.biases())?,
            f16_values: MetalBuffer::from_bytes(runtime, &f16_values)?,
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

    pub fn byte_len(&self) -> usize {
        self.packed_values.byte_len()
            + self.scales.byte_len()
            + self.biases.byte_len()
            + self.f16_values.byte_len()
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

    pub(super) fn f16_values(&self) -> &MetalBuffer<'rt> {
        &self.f16_values
    }
}

impl<'rt> MetalQ4F16ConcatMatrix<'rt> {
    pub(super) fn upload(runtime: &'rt MetalRuntime, weights: &[&Q4AffineMatrix]) -> Result<Self> {
        let first = weights.first().ok_or_else(|| {
            crate::error::RuntimeError::new("q4 f16 concat weights must not be empty")
        })?;
        let in_features = first.in_features();
        let mut out_features = 0_usize;
        let mut bytes = Vec::new();
        for weight in weights {
            if weight.in_features() != in_features {
                return Err(crate::error::RuntimeError::new(format!(
                    "q4 f16 concat weight in_features {} does not match first weight in_features {in_features}",
                    weight.in_features()
                ))
                .into());
            }
            out_features = out_features
                .checked_add(weight.out_features())
                .ok_or_else(|| {
                    crate::error::RuntimeError::new("q4 f16 concat out_features overflow")
                })?;
            bytes.extend_from_slice(&dequantize_f16_bytes(weight)?);
        }
        Ok(Self {
            f16_values: MetalBuffer::from_bytes(runtime, &bytes)?,
            out_features,
            in_features,
        })
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn byte_len(&self) -> usize {
        self.f16_values.byte_len()
    }

    pub(super) fn f16_values(&self) -> &MetalBuffer<'rt> {
        &self.f16_values
    }
}

fn dequantize_f16_bytes(weight: &Q4AffineMatrix) -> Result<Vec<u8>> {
    let values = weight.dequantize_f32()?;
    let mut bytes = Vec::with_capacity(values.len() * std::mem::size_of::<u16>());
    for value in values {
        bytes.extend_from_slice(&f32_to_f16_bits(value).to_ne_bytes());
    }
    Ok(bytes)
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;

    if exponent == 0xff {
        if mantissa == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00;
    }

    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let mantissa_with_hidden_bit = mantissa | 0x80_0000;
        let shift = (14 - half_exponent) as u32;
        let mut half_mantissa = (mantissa_with_hidden_bit >> shift) as u16;
        let round_bit = 1_u32 << (shift - 1);
        let round_mask = round_bit - 1;
        if (mantissa_with_hidden_bit & round_bit) != 0
            && ((mantissa_with_hidden_bit & round_mask) != 0 || (half_mantissa & 1) != 0)
        {
            half_mantissa += 1;
        }
        return sign | half_mantissa;
    }

    let mut half = sign | ((half_exponent as u16) << 10) | ((mantissa >> 13) as u16);
    let round_bits = mantissa & 0x1fff;
    if round_bits > 0x1000 || (round_bits == 0x1000 && (half & 1) != 0) {
        half += 1;
    }
    half
}
