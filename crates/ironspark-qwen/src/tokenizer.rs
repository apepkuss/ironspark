//! Qwen tokenizer boundary.

use std::fs;
use std::path::Path;

use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;
use serde::Deserialize;
use tokenizers::Tokenizer;

/// Local Qwen tokenizer loaded from `tokenizer.json`.
pub struct QwenTokenizer {
    tokenizer: Tokenizer,
    eos_token_id: Option<u32>,
}

impl QwenTokenizer {
    pub fn from_files(
        tokenizer_path: impl AsRef<Path>,
        tokenizer_config_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path.as_ref()).map_err(|error| {
            RuntimeError::new(format!(
                "failed to load tokenizer {}: {error}",
                tokenizer_path.as_ref().display()
            ))
        })?;
        let config_json = fs::read_to_string(tokenizer_config_path.as_ref()).map_err(|error| {
            RuntimeError::new(format!(
                "failed to read tokenizer config {}: {error}",
                tokenizer_config_path.as_ref().display()
            ))
        })?;
        let config = QwenTokenizerConfig::from_json_str(&config_json)?;
        let eos_token_id = config
            .eos_token
            .as_deref()
            .and_then(|token| tokenizer.token_to_id(token));
        Ok(Self {
            tokenizer,
            eos_token_id,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|error| RuntimeError::new(format!("failed to encode text: {error}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, token_ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(token_ids, true).map_err(|error| {
            RuntimeError::new(format!("failed to decode token ids: {error}")).into()
        })
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
struct QwenTokenizerConfig {
    eos_token: Option<String>,
}

impl QwenTokenizerConfig {
    fn from_json_str(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(|error| {
            RuntimeError::new(format!("failed to parse tokenizer config: {error}")).into()
        })
    }
}
