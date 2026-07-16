//! Owned Qwen engine facade for downstream runtime integrations.

use std::path::Path;

use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

use crate::config::QwenMlxConfig;
use crate::generator::{GenerateOptions, GenerateOutput, GeneratedToken, QwenGenerator};
use crate::loader::SafeTensorsShardSet;
use crate::model::{load_qwen_mlx_model_weights_from_shards, QwenMlxModelWeights};

/// Owns the Metal runtime and loaded Qwen weights behind one public crate
/// boundary, so downstream users do not need a direct `ironspark-runtime`
/// dependency.
pub struct QwenMlxEngine {
    runtime: MetalRuntime,
    model: QwenMlxModelWeights,
}

impl QwenMlxEngine {
    /// Load an MLX-format sharded Qwen checkpoint from `model_dir`.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let config_path = model_dir.join("config.json");
        let config_json = std::fs::read_to_string(&config_path).map_err(|error| {
            RuntimeError::new(format!(
                "failed to read Qwen config {}: {error}",
                config_path.display()
            ))
        })?;
        let config = QwenMlxConfig::from_json_str(&config_json)?;
        let shards =
            SafeTensorsShardSet::from_index_file(model_dir.join("model.safetensors.index.json"))?;
        let model = load_qwen_mlx_model_weights_from_shards(&shards, config)?;
        let runtime = MetalRuntime::new()?;
        Ok(Self { runtime, model })
    }

    pub fn config(&self) -> &QwenMlxConfig {
        &self.model.config
    }

    /// Generate token ids while keeping Metal runtime and model ownership
    /// private to this crate.
    pub fn generate_token_ids_streaming<F>(
        &self,
        prompt_token_ids: &[u32],
        max_seq_len: usize,
        options: GenerateOptions,
        mut on_token: F,
    ) -> Result<GenerateOutput>
    where
        F: FnMut(GeneratedToken) -> std::result::Result<(), String>,
    {
        let mut generator = QwenGenerator::new(&self.runtime, &self.model, max_seq_len)?;
        generator.generate_token_ids_streaming(prompt_token_ids, options, |event| {
            on_token(event).map_err(|message| RuntimeError::new(message).into())
        })
    }
}
