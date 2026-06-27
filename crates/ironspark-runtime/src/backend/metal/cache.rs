//! Device-resident Metal KV cache.

use crate::backend::metal::{MetalBuffer, MetalRuntime};
use crate::error::RuntimeError;
use crate::Result;

/// F32 KV cache stored in Metal buffers.
pub struct MetalF32KvCache<'rt> {
    k: MetalBuffer<'rt>,
    v: MetalBuffer<'rt>,
    max_seq_len: usize,
    seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl<'rt> MetalF32KvCache<'rt> {
    pub(super) fn new(
        runtime: &'rt MetalRuntime,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if max_seq_len == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(RuntimeError::new(
                "KV cache max_seq_len, num_kv_heads, and head_dim must be > 0",
            )
            .into());
        }
        let element_count = max_seq_len
            .checked_mul(num_kv_heads)
            .and_then(|value| value.checked_mul(head_dim))
            .ok_or_else(|| RuntimeError::new("KV cache element count overflow"))?;
        let byte_len = element_count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| RuntimeError::new("KV cache byte length overflow"))?;
        Ok(Self {
            k: runtime.alloc_buffer(byte_len)?,
            v: runtime.alloc_buffer(byte_len)?,
            max_seq_len,
            seq_len: 0,
            num_kv_heads,
            head_dim,
        })
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn byte_len(&self) -> usize {
        self.k.byte_len() + self.v.byte_len()
    }

    pub fn read_k_f32(&self) -> Result<Vec<f32>> {
        self.k.read_f32(self.seq_len_values())
    }

    pub fn read_v_f32(&self) -> Result<Vec<f32>> {
        self.v.read_f32(self.seq_len_values())
    }

    pub(super) fn k_buffer(&self) -> &MetalBuffer<'rt> {
        &self.k
    }

    pub(super) fn v_buffer(&self) -> &MetalBuffer<'rt> {
        &self.v
    }

    pub(super) fn values_per_token(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub(super) fn seq_len_values(&self) -> usize {
        self.seq_len * self.values_per_token()
    }

    pub(super) fn append_destination_element_offset(&self, token_count: usize) -> Result<usize> {
        if token_count == 0 {
            return Err(RuntimeError::new("KV cache append token_count must be > 0").into());
        }
        let next_seq_len = self
            .seq_len
            .checked_add(token_count)
            .ok_or_else(|| RuntimeError::new("KV cache seq_len overflow"))?;
        if next_seq_len > self.max_seq_len {
            return Err(RuntimeError::new(format!(
                "KV cache append would exceed max_seq_len {} with seq_len {} and token_count {token_count}",
                self.max_seq_len, self.seq_len
            ))
            .into());
        }
        Ok(self.seq_len_values())
    }

    pub fn mark_appended(&mut self, token_count: usize) {
        self.seq_len += token_count;
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }
}
