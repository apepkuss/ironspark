//! High-level Qwen token generation API.

use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

use crate::generation::QwenMlxMetalSession;
use crate::model::QwenMlxModelWeights;

/// Stop reason for a token-id generation run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenerateFinishReason {
    /// The configured maximum number of new tokens was generated.
    Length,
    /// Generation emitted the configured EOS token.
    EosToken { token_id: u32 },
}

/// Options for greedy token-id generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GenerateOptions {
    max_new_tokens: usize,
    eos_token_id: Option<u32>,
}

impl GenerateOptions {
    pub fn new(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            eos_token_id: None,
        }
    }

    pub fn with_eos_token_id(mut self, eos_token_id: u32) -> Self {
        self.eos_token_id = Some(eos_token_id);
        self
    }

    pub fn max_new_tokens(&self) -> usize {
        self.max_new_tokens
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }
}

/// Result of a token-id generation run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GenerateOutput {
    prompt_len: usize,
    generated_token_ids: Vec<u32>,
    finish_reason: GenerateFinishReason,
    decoded_len: usize,
}

impl GenerateOutput {
    fn new(
        prompt_len: usize,
        generated_token_ids: Vec<u32>,
        finish_reason: GenerateFinishReason,
        decoded_len: usize,
    ) -> Self {
        Self {
            prompt_len,
            generated_token_ids,
            finish_reason,
            decoded_len,
        }
    }

    pub fn prompt_len(&self) -> usize {
        self.prompt_len
    }

    pub fn generated_token_ids(&self) -> &[u32] {
        &self.generated_token_ids
    }

    pub fn finish_reason(&self) -> GenerateFinishReason {
        self.finish_reason
    }

    pub fn decoded_len(&self) -> usize {
        self.decoded_len
    }
}

/// Greedy token-id generator backed by a device-resident Qwen Metal session.
pub struct QwenGenerator<'rt, 'model> {
    session: QwenMlxMetalSession<'rt, 'model>,
    max_seq_len: usize,
    vocab_size: usize,
}

impl<'rt, 'model> QwenGenerator<'rt, 'model> {
    pub fn new(
        runtime: &'rt MetalRuntime,
        model: &'model QwenMlxModelWeights,
        max_seq_len: usize,
    ) -> Result<Self> {
        let session = QwenMlxMetalSession::new(runtime, model, max_seq_len)?;
        Ok(Self {
            session,
            max_seq_len,
            vocab_size: model.config.text_config.vocab_size,
        })
    }

    pub fn decoded_len(&self) -> usize {
        self.session.decoded_len()
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn reset(&mut self) -> Result<()> {
        self.session.reset_decode_cache()
    }

    /// Generate token ids from a non-empty prompt with greedy argmax sampling.
    pub fn generate_token_ids(
        &mut self,
        prompt_token_ids: &[u32],
        options: GenerateOptions,
    ) -> Result<GenerateOutput> {
        validate_generate_request(prompt_token_ids, options, self.max_seq_len, self.vocab_size)?;

        let mut logits = self.session.prefill_last_logits_batched(prompt_token_ids)?;
        let mut generated = Vec::with_capacity(options.max_new_tokens);
        loop {
            let token_id = greedy_token_id(&logits)?;
            generated.push(token_id);
            let next_logits = self.session.decode_logits(token_id)?;

            if options.eos_token_id == Some(token_id) {
                return Ok(GenerateOutput::new(
                    prompt_token_ids.len(),
                    generated,
                    GenerateFinishReason::EosToken { token_id },
                    self.session.decoded_len(),
                ));
            }
            if generated.len() == options.max_new_tokens {
                return Ok(GenerateOutput::new(
                    prompt_token_ids.len(),
                    generated,
                    GenerateFinishReason::Length,
                    self.session.decoded_len(),
                ));
            }
            logits = next_logits;
        }
    }
}

fn validate_generate_request(
    prompt_token_ids: &[u32],
    options: GenerateOptions,
    max_seq_len: usize,
    vocab_size: usize,
) -> Result<()> {
    if prompt_token_ids.is_empty() {
        return Err(RuntimeError::new("QwenGenerator prompt_token_ids must not be empty").into());
    }
    if options.max_new_tokens == 0 {
        return Err(RuntimeError::new("QwenGenerator max_new_tokens must be > 0").into());
    }
    if let Some(eos_token_id) = options.eos_token_id {
        if eos_token_id as usize >= vocab_size {
            return Err(RuntimeError::new(format!(
                "QwenGenerator eos_token_id {eos_token_id} is outside vocab_size {vocab_size}"
            ))
            .into());
        }
    }
    let requested_len = prompt_token_ids
        .len()
        .checked_add(options.max_new_tokens)
        .ok_or_else(|| RuntimeError::new("QwenGenerator requested length overflow"))?;
    if requested_len > max_seq_len {
        return Err(RuntimeError::new(format!(
            "QwenGenerator prompt_len {} + max_new_tokens {} would exceed max_seq_len {max_seq_len}",
            prompt_token_ids.len(),
            options.max_new_tokens
        ))
        .into());
    }
    Ok(())
}

fn greedy_token_id(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() {
        return Err(RuntimeError::new("QwenGenerator logits must not be empty").into());
    }
    let mut best_index = 0_usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in logits.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(RuntimeError::new(format!(
                "QwenGenerator logits contain non-finite value at index {index}"
            ))
            .into());
        }
        if value > best_value {
            best_index = index;
            best_value = value;
        }
    }
    Ok(best_index as u32)
}
