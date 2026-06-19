//! Quantized weight formats used by runtime prototypes.

use crate::error::RuntimeError;
use crate::Result;

/// Row-major affine group-wise 4-bit matrix.
///
/// Each element is an unsigned 4-bit code. Dequantization is:
///
/// `value = code * scale[group] + bias[group]`
///
/// Groups are laid out per output row along the input-feature dimension. The
/// runtime stores two 4-bit codes per byte internally.
#[derive(Clone, Debug, PartialEq)]
pub struct Q4AffineMatrix {
    out_features: usize,
    in_features: usize,
    group_size: usize,
    groups_per_row: usize,
    packed_values: Vec<u8>,
    scales: Vec<f32>,
    biases: Vec<f32>,
}

impl Q4AffineMatrix {
    pub fn from_packed(
        shape: [usize; 2],
        group_size: usize,
        packed_values: Vec<u8>,
        scales: Vec<f32>,
        biases: Vec<f32>,
    ) -> Result<Self> {
        let [out_features, in_features] = shape;
        if out_features == 0 || in_features == 0 {
            return Err(RuntimeError::new("q4 matrix dimensions must be > 0").into());
        }
        if group_size == 0 {
            return Err(RuntimeError::new("q4 group_size must be > 0").into());
        }
        if in_features % group_size != 0 {
            return Err(RuntimeError::new(format!(
                "q4 in_features {in_features} must be divisible by group_size {group_size}"
            ))
            .into());
        }

        let element_count = out_features
            .checked_mul(in_features)
            .ok_or_else(|| RuntimeError::new("q4 matrix element count overflow"))?;
        let expected_packed_len = element_count.div_ceil(2);
        if packed_values.len() != expected_packed_len {
            return Err(RuntimeError::new(format!(
                "q4 packed value byte count {} does not match expected {expected_packed_len}",
                packed_values.len()
            ))
            .into());
        }

        let groups_per_row = in_features / group_size;
        let group_count = out_features
            .checked_mul(groups_per_row)
            .ok_or_else(|| RuntimeError::new("q4 group count overflow"))?;
        if scales.len() != group_count {
            return Err(RuntimeError::new(format!(
                "q4 scale count {} does not match expected {group_count}",
                scales.len()
            ))
            .into());
        }
        if biases.len() != group_count {
            return Err(RuntimeError::new(format!(
                "q4 bias count {} does not match expected {group_count}",
                biases.len()
            ))
            .into());
        }

        Ok(Self {
            out_features,
            in_features,
            group_size,
            groups_per_row,
            packed_values,
            scales,
            biases,
        })
    }

    pub fn from_unpacked(
        shape: [usize; 2],
        group_size: usize,
        values: &[u8],
        scales: &[f32],
        biases: &[f32],
    ) -> Result<Self> {
        let [out_features, in_features] = shape;
        let element_count = out_features
            .checked_mul(in_features)
            .ok_or_else(|| RuntimeError::new("q4 matrix element count overflow"))?;
        if values.len() != element_count {
            return Err(RuntimeError::new(format!(
                "q4 unpacked value count {} does not match expected {element_count}",
                values.len()
            ))
            .into());
        }
        let packed_values = pack_u4(values)?;
        Self::from_packed(
            shape,
            group_size,
            packed_values,
            scales.to_vec(),
            biases.to_vec(),
        )
    }

    /// Builds a q4 affine matrix from MLX-style unsigned 32-bit packed words.
    ///
    /// Each word is interpreted as eight consecutive 4-bit codes, least
    /// significant nibble first, then converted into the runtime's internal
    /// two-codes-per-byte representation.
    pub fn from_mlx_u32_words(
        shape: [usize; 2],
        group_size: usize,
        words: &[u32],
        scales: &[f32],
        biases: &[f32],
    ) -> Result<Self> {
        let [out_features, in_features] = shape;
        let element_count = out_features
            .checked_mul(in_features)
            .ok_or_else(|| RuntimeError::new("q4 matrix element count overflow"))?;
        let expected_word_count = element_count.div_ceil(8);
        if words.len() != expected_word_count {
            return Err(RuntimeError::new(format!(
                "mlx q4 word count {} does not match expected {expected_word_count}",
                words.len()
            ))
            .into());
        }

        let mut values = Vec::with_capacity(element_count);
        for word in words {
            for nibble_index in 0..8 {
                if values.len() == element_count {
                    break;
                }
                values.push(((word >> (nibble_index * 4)) & 0x0f) as u8);
            }
        }

        Self::from_unpacked(shape, group_size, &values, scales, biases)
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

    pub fn packed_values(&self) -> &[u8] {
        &self.packed_values
    }

    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    pub fn biases(&self) -> &[f32] {
        &self.biases
    }

    pub fn dequantize_f32(&self) -> Result<Vec<f32>> {
        let element_count = self
            .out_features
            .checked_mul(self.in_features)
            .ok_or_else(|| RuntimeError::new("q4 dequant element count overflow"))?;
        let mut output = Vec::with_capacity(element_count);
        for index in 0..element_count {
            let row = index / self.in_features;
            let col = index - (row * self.in_features);
            let group = row * self.groups_per_row + col / self.group_size;
            let code = unpack_u4_at(&self.packed_values, index);
            output.push(code as f32 * self.scales[group] + self.biases[group]);
        }
        Ok(output)
    }

    /// Reference f32 linear projection using this q4 affine matrix.
    ///
    /// `input` is row-major `[batch_size, in_features]`; the returned vector is
    /// row-major `[batch_size, out_features]`.
    pub fn linear_f32_reference(
        &self,
        input: &[f32],
        batch_size: usize,
        bias: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let expected_input_count = batch_size
            .checked_mul(self.in_features)
            .ok_or_else(|| RuntimeError::new("linear_f32_reference input count overflow"))?;
        if input.len() != expected_input_count {
            return Err(RuntimeError::new(format!(
                "linear_f32_reference input count {} does not match expected {expected_input_count}",
                input.len()
            ))
            .into());
        }
        if let Some(bias) = bias {
            if bias.len() != self.out_features {
                return Err(RuntimeError::new(format!(
                    "linear_f32_reference bias count {} does not match out_features {}",
                    bias.len(),
                    self.out_features
                ))
                .into());
            }
        }

        let output_count = batch_size
            .checked_mul(self.out_features)
            .ok_or_else(|| RuntimeError::new("linear_f32_reference output count overflow"))?;
        let mut output = vec![0.0_f32; output_count];
        for row in 0..batch_size {
            for out_col in 0..self.out_features {
                let mut sum = bias.map_or(0.0, |bias| bias[out_col]);
                for in_col in 0..self.in_features {
                    let weight_index = out_col * self.in_features + in_col;
                    let group = out_col * self.groups_per_row + in_col / self.group_size;
                    let code = unpack_u4_at(&self.packed_values, weight_index);
                    let weight = code as f32 * self.scales[group] + self.biases[group];
                    sum += input[row * self.in_features + in_col] * weight;
                }
                output[row * self.out_features + out_col] = sum;
            }
        }
        Ok(output)
    }
}

fn pack_u4(values: &[u8]) -> Result<Vec<u8>> {
    let mut packed = Vec::with_capacity(values.len().div_ceil(2));
    for pair in values.chunks(2) {
        let lo = checked_u4(pair[0])?;
        let hi = if pair.len() == 2 {
            checked_u4(pair[1])?
        } else {
            0
        };
        packed.push(lo | (hi << 4));
    }
    Ok(packed)
}

fn checked_u4(value: u8) -> Result<u8> {
    if value > 0x0f {
        return Err(RuntimeError::new(format!("q4 value {value} exceeds 4-bit range")).into());
    }
    Ok(value)
}

fn unpack_u4_at(packed: &[u8], index: usize) -> u8 {
    let byte = packed[index / 2];
    if index.is_multiple_of(2) {
        byte & 0x0f
    } else {
        byte >> 4
    }
}
