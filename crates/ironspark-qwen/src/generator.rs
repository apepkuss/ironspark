//! High-level Qwen token generation API.

use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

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

/// Options for token-id generation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenerateOptions {
    max_new_tokens: usize,
    eos_token_id: Option<u32>,
    sampling: SamplingStrategy,
}

/// Sampling strategy for choosing the next token from logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SamplingStrategy {
    Greedy,
    Sample(SamplingOptions),
}

/// Temperature/top-k/top-p sampling options with deterministic seed control.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingOptions {
    seed: u64,
    temperature: f32,
    top_k: Option<usize>,
    top_p: Option<f32>,
}

impl GenerateOptions {
    pub fn new(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            eos_token_id: None,
            sampling: SamplingStrategy::Greedy,
        }
    }

    pub fn with_eos_token_id(mut self, eos_token_id: u32) -> Self {
        self.eos_token_id = Some(eos_token_id);
        self
    }

    pub fn with_sampling(mut self, sampling: SamplingOptions) -> Self {
        self.sampling = SamplingStrategy::Sample(sampling);
        self
    }

    pub fn max_new_tokens(&self) -> usize {
        self.max_new_tokens
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn sampling(&self) -> SamplingStrategy {
        self.sampling
    }
}

impl SamplingOptions {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            temperature: 1.0,
            top_k: None,
            top_p: None,
        }
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = Some(top_k);
        self
    }

    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    pub fn top_k(&self) -> Option<usize> {
        self.top_k
    }

    pub fn top_p(&self) -> Option<f32> {
        self.top_p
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

/// Token event emitted by streaming generation after the token is committed to
/// the session cache.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GeneratedToken {
    token_id: u32,
    generated_len: usize,
    decoded_len: usize,
}

impl GeneratedToken {
    fn new(token_id: u32, generated_len: usize, decoded_len: usize) -> Self {
        Self {
            token_id,
            generated_len,
            decoded_len,
        }
    }

    pub fn token_id(&self) -> u32 {
        self.token_id
    }

    pub fn generated_len(&self) -> usize {
        self.generated_len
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

    /// Generate token ids from a non-empty prompt.
    pub fn generate_token_ids(
        &mut self,
        prompt_token_ids: &[u32],
        options: GenerateOptions,
    ) -> Result<GenerateOutput> {
        self.generate_token_ids_inner(prompt_token_ids, options, |_| Ok(()))
    }

    /// Generate token ids and invoke `on_token` after each token is committed.
    pub fn generate_token_ids_streaming<F>(
        &mut self,
        prompt_token_ids: &[u32],
        options: GenerateOptions,
        on_token: F,
    ) -> Result<GenerateOutput>
    where
        F: FnMut(GeneratedToken) -> Result<()>,
    {
        self.generate_token_ids_inner(prompt_token_ids, options, on_token)
    }

    fn generate_token_ids_inner<F>(
        &mut self,
        prompt_token_ids: &[u32],
        options: GenerateOptions,
        mut on_token: F,
    ) -> Result<GenerateOutput>
    where
        F: FnMut(GeneratedToken) -> Result<()>,
    {
        validate_generate_request(prompt_token_ids, options, self.max_seq_len, self.vocab_size)?;
        let mut sampler = TokenSampler::new(options.sampling)?;

        let mut logits = self.session.prefill_last_logits_batched(prompt_token_ids)?;
        let mut generated = Vec::with_capacity(options.max_new_tokens);
        loop {
            let token_id = sampler.next_token_id(&logits)?;
            generated.push(token_id);
            let next_logits = self.session.decode_logits(token_id)?;
            on_token(GeneratedToken::new(
                token_id,
                generated.len(),
                self.session.decoded_len(),
            ))?;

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
    validate_sampling_strategy(options.sampling)?;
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

fn validate_sampling_strategy(sampling: SamplingStrategy) -> Result<()> {
    match sampling {
        SamplingStrategy::Greedy => Ok(()),
        SamplingStrategy::Sample(options) => {
            if !options.temperature.is_finite() || options.temperature <= 0.0 {
                return Err(RuntimeError::new(format!(
                    "QwenGenerator sampling temperature must be finite and > 0, got {}",
                    options.temperature
                ))
                .into());
            }
            if options.top_k == Some(0) {
                return Err(RuntimeError::new("QwenGenerator sampling top_k must be > 0").into());
            }
            if let Some(top_p) = options.top_p {
                if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
                    return Err(RuntimeError::new(format!(
                        "QwenGenerator sampling top_p must be finite and in (0, 1], got {top_p}"
                    ))
                    .into());
                }
            }
            Ok(())
        }
    }
}

enum TokenSampler {
    Greedy,
    Sample {
        options: SamplingOptions,
        rng: Box<ChaCha8Rng>,
    },
}

impl TokenSampler {
    fn new(sampling: SamplingStrategy) -> Result<Self> {
        validate_sampling_strategy(sampling)?;
        Ok(match sampling {
            SamplingStrategy::Greedy => Self::Greedy,
            SamplingStrategy::Sample(options) => Self::Sample {
                options,
                rng: Box::new(ChaCha8Rng::seed_from_u64(options.seed)),
            },
        })
    }

    fn next_token_id(&mut self, logits: &[f32]) -> Result<u32> {
        match self {
            Self::Greedy => greedy_token_id(logits),
            Self::Sample { options, rng } => sample_token_id(logits, *options, rng.as_mut()),
        }
    }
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

fn sample_token_id(logits: &[f32], options: SamplingOptions, rng: &mut ChaCha8Rng) -> Result<u32> {
    let mut candidates = sorted_sampling_candidates(logits, options.temperature)?;
    if let Some(top_k) = options.top_k {
        candidates.truncate(top_k.min(candidates.len()));
    }

    let mut weights = softmax_weights(&candidates)?;
    if let Some(top_p) = options.top_p {
        apply_top_p(&mut weights, top_p)?;
    }

    let total_weight = weights
        .iter()
        .map(|candidate| candidate.weight)
        .sum::<f64>();
    if total_weight <= 0.0 || !total_weight.is_finite() {
        return Err(RuntimeError::new("QwenGenerator sampling weights are invalid").into());
    }

    let mut target = rng.random::<f64>() * total_weight;
    for candidate in &weights {
        if target <= candidate.weight {
            return usize_to_token_id(candidate.token_index);
        }
        target -= candidate.weight;
    }

    weights
        .last()
        .map(|candidate| candidate.token_index)
        .ok_or_else(|| RuntimeError::new("QwenGenerator sampling candidate set is empty").into())
        .and_then(usize_to_token_id)
}

fn sorted_sampling_candidates(logits: &[f32], temperature: f32) -> Result<Vec<SamplingCandidate>> {
    if logits.is_empty() {
        return Err(RuntimeError::new("QwenGenerator logits must not be empty").into());
    }
    let mut candidates = Vec::with_capacity(logits.len());
    for (index, value) in logits.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(RuntimeError::new(format!(
                "QwenGenerator logits contain non-finite value at index {index}"
            ))
            .into());
        }
        candidates.push(SamplingCandidate {
            token_index: index,
            scaled_logit: value / temperature,
        });
    }
    candidates.sort_by(|left, right| {
        right
            .scaled_logit
            .total_cmp(&left.scaled_logit)
            .then_with(|| left.token_index.cmp(&right.token_index))
    });
    Ok(candidates)
}

fn softmax_weights(candidates: &[SamplingCandidate]) -> Result<Vec<WeightedSamplingCandidate>> {
    let max_logit = candidates
        .first()
        .ok_or_else(|| RuntimeError::new("QwenGenerator sampling candidate set is empty"))?
        .scaled_logit;
    candidates
        .iter()
        .map(|candidate| {
            let weight = f64::from(candidate.scaled_logit - max_logit).exp();
            if !weight.is_finite() {
                return Err(
                    RuntimeError::new("QwenGenerator sampling produced non-finite weight").into(),
                );
            }
            Ok(WeightedSamplingCandidate {
                token_index: candidate.token_index,
                weight,
            })
        })
        .collect()
}

fn apply_top_p(candidates: &mut Vec<WeightedSamplingCandidate>, top_p: f32) -> Result<()> {
    let total_weight = candidates
        .iter()
        .map(|candidate| candidate.weight)
        .sum::<f64>();
    if total_weight <= 0.0 || !total_weight.is_finite() {
        return Err(RuntimeError::new("QwenGenerator sampling weights are invalid").into());
    }

    let mut cumulative = 0.0_f64;
    let mut keep_len = candidates.len();
    for (index, candidate) in candidates.iter().enumerate() {
        cumulative += candidate.weight / total_weight;
        if cumulative >= f64::from(top_p) {
            keep_len = index + 1;
            break;
        }
    }
    candidates.truncate(keep_len.max(1));
    Ok(())
}

fn usize_to_token_id(index: usize) -> Result<u32> {
    u32::try_from(index).map_err(|_| {
        RuntimeError::new(format!("QwenGenerator token index {index} exceeds u32")).into()
    })
}

#[derive(Clone, Copy, Debug)]
struct SamplingCandidate {
    token_index: usize,
    scaled_logit: f32,
}

#[derive(Clone, Copy, Debug)]
struct WeightedSamplingCandidate {
    token_index: usize,
    weight: f64,
}
