//! Qwen KV cache boundary.

use ironspark_runtime::backend::metal::{MetalF32KvCache, MetalRuntime};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

#[derive(Clone, Debug, PartialEq)]
pub struct QwenFullAttentionKvCache {
    num_key_value_heads: usize,
    head_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl QwenFullAttentionKvCache {
    pub fn new(num_key_value_heads: usize, head_dim: usize) -> Result<Self> {
        if num_key_value_heads == 0 || head_dim == 0 {
            return Err(
                RuntimeError::new("KV cache num_key_value_heads and head_dim must be > 0").into(),
            );
        }
        Ok(Self {
            num_key_value_heads,
            head_dim,
            k: Vec::new(),
            v: Vec::new(),
        })
    }

    pub fn seq_len(&self) -> usize {
        self.k.len() / self.values_per_token()
    }

    pub fn num_key_value_heads(&self) -> usize {
        self.num_key_value_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn k(&self) -> &[f32] {
        &self.k
    }

    pub fn v(&self) -> &[f32] {
        &self.v
    }

    pub fn append(&mut self, k: &[f32], v: &[f32], token_count: usize) -> Result<()> {
        if token_count == 0 {
            return Err(RuntimeError::new("KV cache token_count must be > 0").into());
        }
        let expected = token_count
            .checked_mul(self.values_per_token())
            .ok_or_else(|| RuntimeError::new("KV cache append count overflow"))?;
        if k.len() != expected {
            return Err(RuntimeError::new(format!(
                "KV cache k count {} does not match expected {expected}",
                k.len()
            ))
            .into());
        }
        if v.len() != expected {
            return Err(RuntimeError::new(format!(
                "KV cache v count {} does not match expected {expected}",
                v.len()
            ))
            .into());
        }
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
        Ok(())
    }

    fn values_per_token(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}

/// Qwen full-attention KV cache stored in Metal buffers.
pub struct QwenFullAttentionMetalKvCache<'rt> {
    cache: MetalF32KvCache<'rt>,
}

impl<'rt> QwenFullAttentionMetalKvCache<'rt> {
    pub fn new(
        runtime: &'rt MetalRuntime,
        num_key_value_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        Ok(Self {
            cache: runtime.alloc_f32_kv_cache(max_seq_len, num_key_value_heads, head_dim)?,
        })
    }

    pub fn max_seq_len(&self) -> usize {
        self.cache.max_seq_len()
    }

    pub fn seq_len(&self) -> usize {
        self.cache.seq_len()
    }

    pub fn num_key_value_heads(&self) -> usize {
        self.cache.num_kv_heads()
    }

    pub fn head_dim(&self) -> usize {
        self.cache.head_dim()
    }

    pub fn read_k_f32(&self) -> Result<Vec<f32>> {
        self.cache.read_k_f32()
    }

    pub fn read_v_f32(&self) -> Result<Vec<f32>> {
        self.cache.read_v_f32()
    }

    pub(crate) fn runtime_cache(&self) -> &MetalF32KvCache<'rt> {
        &self.cache
    }

    pub(crate) fn runtime_cache_mut(&mut self) -> &mut MetalF32KvCache<'rt> {
        &mut self.cache
    }
}
