use std::fs;
use std::path::{Path, PathBuf};

use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::generation::{qwen_mlx_prefill_logits_metal_fused, QwenMlxMetalSession};
use ironspark_qwen::loader::{
    load_mlx_dense_tensor_by_name_from_shards, load_mlx_q4_affine_tensor_by_name_from_shards,
    load_qwen_mlx_full_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_full_attention_layer_q4_from_shards,
    load_qwen_mlx_linear_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_linear_attention_layer_q4_from_shards, SafeTensorDType, SafeTensorsShardSet,
};
use ironspark_qwen::model::{
    load_qwen_mlx_model_weights_from_shards, QwenMlxFullAttentionLayerWeights, QwenMlxLayerWeights,
    QwenMlxLinearAttentionLayerWeights, QwenMlxModelWeights,
};
use ironspark_runtime::backend::metal::MetalRuntime;

#[test]
#[ignore = "requires local Qwen3.5-4B MLX checkpoint under ~/.ironmlx/models"]
fn qwen35_4b_partial_checkpoint_session_matches_stateless_metal_prefill() {
    let snapshot = qwen35_4b_snapshot_dir().expect("find local Qwen3.5-4B MLX snapshot");
    let config_json = fs::read_to_string(snapshot.join("config.json")).expect("read config");
    let config = QwenMlxConfig::from_json_str(&config_json).expect("parse config");
    let shards =
        SafeTensorsShardSet::from_index_file(snapshot.join("model.safetensors.index.json"))
            .expect("load shard index");
    let model = load_qwen35_partial_linear_full_model(&shards, config).expect("load partial model");
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let prefix = [1_u32, 2];
    let next_token = 3_u32;
    let mut session = QwenMlxMetalSession::new(&runtime, &model, 8).expect("create session");

    let session_prefix = session.prefill_logits(&prefix).expect("session prefill");
    let stateless_prefix =
        qwen_mlx_prefill_logits_metal_fused(&runtime, &prefix, &model).expect("stateless prefill");
    assert_max_diff("prefix logits", &session_prefix, &stateless_prefix, 1.0e-3);
    assert_eq!(session.decoded_len(), prefix.len());

    let session_next = session.decode_logits(next_token).expect("session decode");
    let stateless_all = qwen_mlx_prefill_logits_metal_fused(&runtime, &[1, 2, next_token], &model)
        .expect("stateless full prefill");
    let vocab_size = model.config.text_config.vocab_size;
    assert_max_diff(
        "next logits",
        &session_next,
        &stateless_all[2 * vocab_size..3 * vocab_size],
        1.0e-3,
    );
    assert_eq!(session.decoded_len(), prefix.len() + 1);
}

#[test]
#[ignore = "loads and runs the full local Qwen3.5-4B MLX checkpoint"]
fn qwen35_4b_full_checkpoint_session_smoke_runs_prefill_and_decode_logits() {
    let snapshot = qwen35_4b_snapshot_dir().expect("find local Qwen3.5-4B MLX snapshot");
    let config_json = fs::read_to_string(snapshot.join("config.json")).expect("read config");
    let config = QwenMlxConfig::from_json_str(&config_json).expect("parse config");
    let shards =
        SafeTensorsShardSet::from_index_file(snapshot.join("model.safetensors.index.json"))
            .expect("load shard index");
    let vocab_size = config.text_config.vocab_size;
    let model = load_qwen_mlx_model_weights_from_shards(&shards, config).expect("load full model");
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let mut session = QwenMlxMetalSession::new(&runtime, &model, 4).expect("create session");

    let prefill = session
        .prefill_last_logits_batched(&[1])
        .expect("full model prefill");
    assert_eq!(prefill.len(), vocab_size);
    assert_all_finite("full prefill logits", &prefill);
    assert_eq!(session.decoded_len(), 1);

    let decode = session.decode_logits(2).expect("full model decode");
    assert_eq!(decode.len(), vocab_size);
    assert_all_finite("full decode logits", &decode);
    assert_eq!(session.decoded_len(), 2);
}

#[test]
#[ignore = "requires local Qwen3.5-4B MLX checkpoint under ~/.ironmlx/models"]
fn qwen35_4b_partial_session_release_prefill_scratch_drops_allocation_and_decode_still_runs() {
    let snapshot = qwen35_4b_snapshot_dir().expect("find local Qwen3.5-4B MLX snapshot");
    let config_json = fs::read_to_string(snapshot.join("config.json")).expect("read config");
    let config = QwenMlxConfig::from_json_str(&config_json).expect("parse config");
    let shards =
        SafeTensorsShardSet::from_index_file(snapshot.join("model.safetensors.index.json"))
            .expect("load shard index");
    let model = load_qwen35_partial_linear_full_model(&shards, config).expect("load partial model");
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let mut session = QwenMlxMetalSession::new(&runtime, &model, 8).expect("create session");

    let prefill = session
        .prefill_hidden_batched(&[1, 2])
        .expect("session prefill");
    assert_eq!(prefill.len(), 2 * model.config.text_config.hidden_size);

    let before_release = session.allocation_report();
    assert!(
        before_release.prefill_scratch_bytes > 0,
        "prefill should allocate reusable prefill scratch"
    );

    let released_bytes = session.release_prefill_scratch();
    assert_eq!(released_bytes, before_release.prefill_scratch_bytes);

    let after_release = session.allocation_report();
    assert_eq!(after_release.prefill_scratch_bytes, 0);
    assert_eq!(
        after_release.total_bytes() + released_bytes,
        before_release.total_bytes()
    );

    let decode = session.decode_hidden(3).expect("decode after release");
    assert_eq!(decode.len(), model.config.text_config.hidden_size);
    assert_all_finite("decode hidden after release", &decode);
}

fn load_qwen35_partial_linear_full_model(
    shards: &SafeTensorsShardSet,
    mut config: QwenMlxConfig,
) -> ironspark_runtime::Result<QwenMlxModelWeights> {
    let group_size = config.quantization.group_size;
    let bits = config.quantization.bits;
    config.text_config.num_hidden_layers = 2;
    config.text_config.layer_types =
        vec!["linear_attention".to_string(), "full_attention".to_string()];

    Ok(QwenMlxModelWeights {
        embed_tokens: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            "language_model.model.embed_tokens",
            group_size,
            bits,
        )?,
        layers: vec![
            QwenMlxLayerWeights::LinearAttention(Box::new(QwenMlxLinearAttentionLayerWeights {
                q4: load_qwen_mlx_linear_attention_layer_q4_from_shards(
                    shards, 0, group_size, bits,
                )?,
                dense: load_qwen_mlx_linear_attention_layer_dense_weights_from_shards(shards, 0)?,
            })),
            QwenMlxLayerWeights::FullAttention(Box::new(QwenMlxFullAttentionLayerWeights {
                q4: load_qwen_mlx_full_attention_layer_q4_from_shards(shards, 3, group_size, bits)?,
                dense: load_qwen_mlx_full_attention_layer_dense_weights_from_shards(shards, 3)?,
            })),
        ],
        norm_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            "language_model.model.norm.weight",
            SafeTensorDType::BF16,
        )?,
        config,
    })
}

fn qwen35_4b_snapshot_dir() -> Option<PathBuf> {
    let root = std::env::var_os("IRONSPARK_QWEN35_4B_MLX_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME is set"))
                .join(".ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit")
        });
    if root.join("config.json").is_file() && root.join("model.safetensors.index.json").is_file() {
        return Some(root);
    }
    let snapshots = root.join("snapshots");
    let mut candidates = fs::read_dir(snapshots)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| is_qwen35_4b_snapshot(path))
        .collect::<Vec<_>>();
    candidates.sort();
    candidates.into_iter().next()
}

fn is_qwen35_4b_snapshot(path: &Path) -> bool {
    path.join("config.json").is_file() && path.join("model.safetensors.index.json").is_file()
}

fn assert_all_finite(name: &str, values: &[f32]) {
    let first_non_finite = values.iter().position(|value| !value.is_finite());
    assert!(
        first_non_finite.is_none(),
        "{name} contains non-finite value at {:?}",
        first_non_finite
    );
}

fn assert_max_diff(name: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{name} length mismatch: actual={}, expected={}",
        actual.len(),
        expected.len()
    );
    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= tolerance,
        "{name} max diff {max_diff} exceeds tolerance {tolerance}"
    );
}
