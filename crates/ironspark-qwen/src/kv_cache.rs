//! Qwen KV cache boundary.

use ironspark_runtime::backend::metal::{MetalF32KvCache, MetalRuntime};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::tensor::Tensor;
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

#[derive(Clone, Debug, PartialEq)]
pub struct QwenLinearAttentionCache {
    num_key_heads: usize,
    num_value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    qkv_features: usize,
    conv_kernel_dim: usize,
    seq_len: usize,
    conv_history: Vec<f32>,
    recurrent_state: Vec<f32>,
}

impl QwenLinearAttentionCache {
    pub fn new(
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        qkv_features: usize,
        conv_kernel_dim: usize,
    ) -> Result<Self> {
        validate_linear_attention_cache_dims(
            num_key_heads,
            num_value_heads,
            key_head_dim,
            value_head_dim,
            qkv_features,
            conv_kernel_dim,
            "linear attention cache",
        )?;
        let state_len = num_value_heads
            .checked_mul(value_head_dim)
            .and_then(|value| value.checked_mul(key_head_dim))
            .ok_or_else(|| RuntimeError::new("linear attention cache state length overflow"))?;
        Ok(Self {
            num_key_heads,
            num_value_heads,
            key_head_dim,
            value_head_dim,
            qkv_features,
            conv_kernel_dim,
            seq_len: 0,
            conv_history: Vec::new(),
            recurrent_state: vec![0.0; state_len],
        })
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub(crate) fn history_len(&self) -> usize {
        self.seq_len.min(self.conv_history_capacity())
    }

    pub(crate) fn conv_history(&self) -> &[f32] {
        &self.conv_history
    }

    pub(crate) fn recurrent_state_mut(&mut self) -> &mut [f32] {
        &mut self.recurrent_state
    }

    pub(crate) fn recurrent_state(&self) -> &[f32] {
        &self.recurrent_state
    }

    pub(crate) fn append_qkv_to_history(&mut self, qkv: &[f32]) -> Result<()> {
        if qkv.len() != self.qkv_features {
            return Err(RuntimeError::new(format!(
                "linear attention cache qkv count {} does not match qkv_features {}",
                qkv.len(),
                self.qkv_features
            ))
            .into());
        }
        let capacity = self.conv_history_capacity();
        if capacity == 0 {
            return Ok(());
        }
        if self.history_len() < capacity {
            self.conv_history.extend_from_slice(qkv);
        } else {
            self.conv_history.copy_within(self.qkv_features.., 0);
            let start = (capacity - 1) * self.qkv_features;
            self.conv_history[start..start + self.qkv_features].copy_from_slice(qkv);
        }
        Ok(())
    }

    pub(crate) fn mark_decoded(&mut self) {
        self.seq_len += 1;
    }

    fn conv_history_capacity(&self) -> usize {
        self.conv_kernel_dim - 1
    }
}

/// Qwen linear-attention decode state stored in Metal buffers.
pub struct QwenLinearAttentionMetalCache<'rt> {
    conv_kernel_dim: usize,
    seq_len: usize,
    conv_history: Tensor<'rt>,
    recurrent_state: Tensor<'rt>,
}

impl<'rt> QwenLinearAttentionMetalCache<'rt> {
    pub fn new(
        runtime: &'rt MetalRuntime,
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        qkv_features: usize,
        conv_kernel_dim: usize,
    ) -> Result<Self> {
        validate_linear_attention_cache_dims(
            num_key_heads,
            num_value_heads,
            key_head_dim,
            value_head_dim,
            qkv_features,
            conv_kernel_dim,
            "linear attention metal cache",
        )?;
        let history_capacity = conv_kernel_dim - 1;
        let state_rows = num_value_heads
            .checked_mul(value_head_dim)
            .ok_or_else(|| RuntimeError::new("linear attention metal cache state row overflow"))?;
        Ok(Self {
            conv_kernel_dim,
            seq_len: 0,
            conv_history: runtime.zeros_f32([history_capacity, qkv_features])?,
            recurrent_state: runtime.zeros_f32([state_rows, key_head_dim])?,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub(crate) fn history_len(&self) -> usize {
        self.seq_len.min(self.conv_history_capacity())
    }

    pub(crate) fn conv_history(&self) -> &Tensor<'rt> {
        &self.conv_history
    }

    pub(crate) fn recurrent_state(&self) -> &Tensor<'rt> {
        &self.recurrent_state
    }

    pub(crate) fn hydrate_from_host(
        &mut self,
        runtime: &'rt MetalRuntime,
        seq_len: usize,
        conv_history: &[f32],
        recurrent_state: &[f32],
    ) -> Result<()> {
        let history_dims = self.conv_history.shape().dims().to_vec();
        let expected_history = history_dims.iter().product::<usize>();
        if conv_history.len() != expected_history {
            return Err(RuntimeError::new(format!(
                "linear attention metal cache hydrate conv_history count {} does not match expected {expected_history}",
                conv_history.len()
            ))
            .into());
        }
        let state_dims = self.recurrent_state.shape().dims().to_vec();
        let expected_state = state_dims.iter().product::<usize>();
        if recurrent_state.len() != expected_state {
            return Err(RuntimeError::new(format!(
                "linear attention metal cache hydrate recurrent_state count {} does not match expected {expected_state}",
                recurrent_state.len()
            ))
            .into());
        }
        self.conv_history = runtime.tensor_from_f32_slice(history_dims, conv_history)?;
        self.recurrent_state = runtime.tensor_from_f32_slice(state_dims, recurrent_state)?;
        self.seq_len = seq_len;
        Ok(())
    }

    pub(crate) fn mark_decoded(&mut self) {
        self.seq_len += 1;
    }

    fn conv_history_capacity(&self) -> usize {
        self.conv_kernel_dim - 1
    }
}

fn validate_linear_attention_cache_dims(
    num_key_heads: usize,
    num_value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    qkv_features: usize,
    conv_kernel_dim: usize,
    op: &str,
) -> Result<()> {
    if num_key_heads == 0
        || num_value_heads == 0
        || key_head_dim == 0
        || value_head_dim == 0
        || qkv_features == 0
        || conv_kernel_dim == 0
    {
        return Err(RuntimeError::new(format!("{op} dimensions must be > 0")).into());
    }
    if !num_value_heads.is_multiple_of(num_key_heads) {
        return Err(RuntimeError::new(format!(
            "{op} num_value_heads {num_value_heads} must be divisible by num_key_heads {num_key_heads}"
        ))
        .into());
    }
    let expected_qkv_features = num_key_heads
        .checked_mul(key_head_dim)
        .and_then(|value| value.checked_mul(2))
        .and_then(|value| value.checked_add(num_value_heads * value_head_dim))
        .ok_or_else(|| RuntimeError::new(format!("{op} qkv_features overflow")))?;
    if qkv_features != expected_qkv_features {
        return Err(RuntimeError::new(format!(
            "{op} qkv_features {qkv_features} does not match expected {expected_qkv_features}"
        ))
        .into());
    }
    Ok(())
}
