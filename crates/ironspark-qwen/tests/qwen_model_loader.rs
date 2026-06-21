use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::loader::SafeTensorDType;
use ironspark_qwen::model::{
    load_qwen_mlx_model_weights, load_qwen_mlx_model_weights_from_shard_index, QwenMlxLayerWeights,
};

#[test]
fn loads_mixed_qwen_mlx_model_weights_from_layer_types() {
    let config = QwenMlxConfig::from_json_str(QWEN_MINI_CONFIG_JSON).expect("parse config");
    let mut checkpoint = MiniSafeTensorsBuilder::default();

    checkpoint.push_q4("language_model.model.embed_tokens", 4, 8, 0.5, -1.0);
    push_linear_layer(&mut checkpoint, 0);
    push_full_layer(&mut checkpoint, 1);
    checkpoint.push_dense(
        "language_model.model.norm.weight",
        SafeTensorDType::BF16,
        &[8],
        &[1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5],
    );
    let path = checkpoint.write_temp("qwen_model");

    let model = load_qwen_mlx_model_weights(&path, config).expect("load model weights");

    assert_eq!(
        model.embed_tokens.metadata.base_name,
        "language_model.model.embed_tokens"
    );
    assert_eq!(model.embed_tokens.matrix.out_features(), 4);
    assert_eq!(model.embed_tokens.matrix.in_features(), 8);
    assert_eq!(model.layers.len(), 2);
    assert_eq!(
        model.norm_weight.metadata.name,
        "language_model.model.norm.weight"
    );
    assert_eq!(model.norm_weight.metadata.shape, vec![8]);

    match &model.layers[0] {
        QwenMlxLayerWeights::LinearAttention(layer) => {
            assert_eq!(layer.q4.layer_index, 0);
            assert_eq!(layer.dense.layer_index, 0);
            assert_eq!(layer.q4.in_proj_qkv.matrix.out_features(), 2);
            assert_eq!(layer.q4.out_proj.matrix.in_features(), 8);
            assert_eq!(layer.dense.a_log.metadata.dtype, SafeTensorDType::F32);
            assert_eq!(layer.dense.conv1d_weight.metadata.shape, vec![2, 4, 1]);
        }
        layer => panic!("expected linear attention layer, got {layer:?}"),
    }

    match &model.layers[1] {
        QwenMlxLayerWeights::FullAttention(layer) => {
            assert_eq!(layer.q4.layer_index, 1);
            assert_eq!(layer.dense.layer_index, 1);
            assert_eq!(layer.q4.q_proj.matrix.out_features(), 2);
            assert_eq!(layer.q4.o_proj.matrix.out_features(), 2);
            assert_eq!(layer.dense.q_norm_weight.metadata.shape, vec![2]);
            assert_eq!(layer.dense.k_norm_weight.metadata.shape, vec![2]);
        }
        layer => panic!("expected full attention layer, got {layer:?}"),
    }

    fs::remove_file(path).expect("remove temp safetensors");
}

#[test]
fn loads_mixed_qwen_mlx_model_weights_from_sharded_index() {
    let config = QwenMlxConfig::from_json_str(QWEN_MINI_CONFIG_JSON).expect("parse config");
    let mut first_shard = MiniSafeTensorsBuilder::default();
    first_shard.push_q4("language_model.model.embed_tokens", 4, 8, 0.5, -1.0);
    push_linear_layer(&mut first_shard, 0);
    let first_path = first_shard.write_temp("qwen_model_shard_a");

    let mut second_shard = MiniSafeTensorsBuilder::default();
    push_full_layer(&mut second_shard, 1);
    second_shard.push_dense(
        "language_model.model.norm.weight",
        SafeTensorDType::BF16,
        &[8],
        &[1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5],
    );
    let second_path = second_shard.write_temp("qwen_model_shard_b");
    let index_path = write_temp_shard_index(&[&first_path, &second_path], "qwen_model_index");

    let model =
        load_qwen_mlx_model_weights_from_shard_index(&index_path, config).expect("load model");

    assert_eq!(model.embed_tokens.matrix.out_features(), 4);
    assert_eq!(model.layers.len(), 2);
    assert_eq!(model.norm_weight.metadata.shape, vec![8]);
    match &model.layers[0] {
        QwenMlxLayerWeights::LinearAttention(layer) => {
            assert_eq!(layer.q4.in_proj_qkv.matrix.out_features(), 2);
            assert_eq!(layer.dense.a_log.metadata.dtype, SafeTensorDType::F32);
        }
        layer => panic!("expected linear attention layer, got {layer:?}"),
    }
    match &model.layers[1] {
        QwenMlxLayerWeights::FullAttention(layer) => {
            assert_eq!(layer.q4.q_proj.matrix.out_features(), 2);
            assert_eq!(layer.dense.q_norm_weight.metadata.shape, vec![2]);
        }
        layer => panic!("expected full attention layer, got {layer:?}"),
    }

    fs::remove_file(index_path).expect("remove temp shard index");
    fs::remove_file(first_path).expect("remove temp shard a");
    fs::remove_file(second_path).expect("remove temp shard b");
}

#[test]
fn rejects_unknown_qwen_mlx_layer_type_before_loading_payloads() {
    let config =
        QwenMlxConfig::from_json_str(QWEN_UNKNOWN_LAYER_CONFIG_JSON).expect("parse config");
    let path = MiniSafeTensorsBuilder::default().write_temp("unknown_layer");

    let error = load_qwen_mlx_model_weights(&path, config).expect_err("unknown layer should fail");

    assert!(
        error
            .to_string()
            .contains("unsupported Qwen MLX layer type mystery_attention at index 0"),
        "unexpected error: {error}"
    );

    fs::remove_file(path).expect("remove temp safetensors");
}

#[test]
fn rejects_qwen_mlx_layer_type_count_mismatch() {
    let config =
        QwenMlxConfig::from_json_str(QWEN_LAYER_COUNT_MISMATCH_CONFIG_JSON).expect("parse config");
    let path = MiniSafeTensorsBuilder::default().write_temp("layer_count");

    let error = load_qwen_mlx_model_weights(&path, config).expect_err("mismatch should fail");

    assert!(
        error
            .to_string()
            .contains("layer_types length 1 does not match num_hidden_layers 2"),
        "unexpected error: {error}"
    );

    fs::remove_file(path).expect("remove temp safetensors");
}

const QWEN_MINI_CONFIG_JSON: &str = r#"{
  "model_type": "qwen3_5",
  "architectures": ["Qwen3_5ForConditionalGeneration"],
  "quantization": {"group_size": 8, "bits": 4, "mode": "affine"},
  "quantization_config": {"group_size": 8, "bits": 4, "mode": "affine"},
  "text_config": {
    "hidden_size": 8,
    "intermediate_size": 3,
    "head_dim": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "linear_key_head_dim": 1,
    "linear_value_head_dim": 2,
    "linear_num_key_heads": 1,
    "linear_num_value_heads": 1,
    "linear_conv_kernel_dim": 4,
    "num_hidden_layers": 2,
    "partial_rotary_factor": 1.0,
    "rms_norm_eps": 1e-6,
    "rope_theta": 100,
    "vocab_size": 4,
    "layer_types": ["linear_attention", "full_attention"]
  }
}"#;

const QWEN_UNKNOWN_LAYER_CONFIG_JSON: &str = r#"{
  "model_type": "qwen3_5",
  "architectures": ["Qwen3_5ForConditionalGeneration"],
  "quantization": {"group_size": 8, "bits": 4, "mode": "affine"},
  "quantization_config": {"group_size": 8, "bits": 4, "mode": "affine"},
  "text_config": {
    "hidden_size": 8,
    "intermediate_size": 3,
    "head_dim": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "linear_key_head_dim": 1,
    "linear_value_head_dim": 2,
    "linear_num_key_heads": 1,
    "linear_num_value_heads": 1,
    "linear_conv_kernel_dim": 4,
    "num_hidden_layers": 1,
    "partial_rotary_factor": 1.0,
    "rms_norm_eps": 1e-6,
    "rope_theta": 100,
    "vocab_size": 4,
    "layer_types": ["mystery_attention"]
  }
}"#;

const QWEN_LAYER_COUNT_MISMATCH_CONFIG_JSON: &str = r#"{
  "model_type": "qwen3_5",
  "architectures": ["Qwen3_5ForConditionalGeneration"],
  "quantization": {"group_size": 8, "bits": 4, "mode": "affine"},
  "quantization_config": {"group_size": 8, "bits": 4, "mode": "affine"},
  "text_config": {
    "hidden_size": 8,
    "intermediate_size": 3,
    "head_dim": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "linear_key_head_dim": 1,
    "linear_value_head_dim": 2,
    "linear_num_key_heads": 1,
    "linear_num_value_heads": 1,
    "linear_conv_kernel_dim": 4,
    "num_hidden_layers": 2,
    "partial_rotary_factor": 1.0,
    "rms_norm_eps": 1e-6,
    "rope_theta": 100,
    "vocab_size": 4,
    "layer_types": ["linear_attention"]
  }
}"#;

fn push_linear_layer(checkpoint: &mut MiniSafeTensorsBuilder, layer_index: usize) {
    let prefix = format!("language_model.model.layers.{layer_index}");
    checkpoint.push_q4(
        &format!("{prefix}.linear_attn.in_proj_qkv"),
        2,
        8,
        0.5,
        -1.0,
    );
    checkpoint.push_q4(&format!("{prefix}.linear_attn.in_proj_z"), 2, 8, 0.25, 0.0);
    checkpoint.push_q4(&format!("{prefix}.linear_attn.in_proj_a"), 1, 8, 1.0, 0.0);
    checkpoint.push_q4(&format!("{prefix}.linear_attn.in_proj_b"), 1, 8, 1.0, 1.0);
    checkpoint.push_q4(&format!("{prefix}.linear_attn.out_proj"), 2, 8, 0.5, 0.0);
    push_mlp(checkpoint, &prefix);
    checkpoint.push_dense(
        &format!("{prefix}.input_layernorm.weight"),
        SafeTensorDType::BF16,
        &[8],
        &[1.0; 8],
    );
    checkpoint.push_dense(
        &format!("{prefix}.post_attention_layernorm.weight"),
        SafeTensorDType::BF16,
        &[8],
        &[2.0; 8],
    );
    checkpoint.push_dense(
        &format!("{prefix}.linear_attn.A_log"),
        SafeTensorDType::F32,
        &[2],
        &[0.125, -0.25],
    );
    checkpoint.push_dense(
        &format!("{prefix}.linear_attn.conv1d.weight"),
        SafeTensorDType::BF16,
        &[2, 4, 1],
        &[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
    );
    checkpoint.push_dense(
        &format!("{prefix}.linear_attn.dt_bias"),
        SafeTensorDType::BF16,
        &[2],
        &[0.5, 1.0],
    );
    checkpoint.push_dense(
        &format!("{prefix}.linear_attn.norm.weight"),
        SafeTensorDType::BF16,
        &[2],
        &[1.5, 2.0],
    );
}

fn push_full_layer(checkpoint: &mut MiniSafeTensorsBuilder, layer_index: usize) {
    let prefix = format!("language_model.model.layers.{layer_index}");
    checkpoint.push_q4(&format!("{prefix}.self_attn.q_proj"), 2, 8, 0.5, -1.0);
    checkpoint.push_q4(&format!("{prefix}.self_attn.k_proj"), 1, 8, 0.25, 0.0);
    checkpoint.push_q4(&format!("{prefix}.self_attn.v_proj"), 1, 8, 0.25, 0.5);
    checkpoint.push_q4(&format!("{prefix}.self_attn.o_proj"), 2, 8, 1.0, 0.0);
    push_mlp(checkpoint, &prefix);
    checkpoint.push_dense(
        &format!("{prefix}.input_layernorm.weight"),
        SafeTensorDType::BF16,
        &[8],
        &[1.0; 8],
    );
    checkpoint.push_dense(
        &format!("{prefix}.post_attention_layernorm.weight"),
        SafeTensorDType::BF16,
        &[8],
        &[2.0; 8],
    );
    checkpoint.push_dense(
        &format!("{prefix}.self_attn.q_norm.weight"),
        SafeTensorDType::BF16,
        &[2],
        &[0.25, 0.5],
    );
    checkpoint.push_dense(
        &format!("{prefix}.self_attn.k_norm.weight"),
        SafeTensorDType::BF16,
        &[2],
        &[0.75, 1.0],
    );
}

fn push_mlp(checkpoint: &mut MiniSafeTensorsBuilder, layer_prefix: &str) {
    checkpoint.push_q4(&format!("{layer_prefix}.mlp.gate_proj"), 3, 8, 0.5, 0.0);
    checkpoint.push_q4(&format!("{layer_prefix}.mlp.up_proj"), 3, 8, 0.5, 1.0);
    checkpoint.push_q4(&format!("{layer_prefix}.mlp.down_proj"), 2, 8, 2.0, -1.0);
}

#[derive(Default)]
struct MiniSafeTensorsBuilder {
    header: serde_json::Map<String, serde_json::Value>,
    payload: Vec<u8>,
}

impl MiniSafeTensorsBuilder {
    fn push_q4(
        &mut self,
        base_name: &str,
        out_features: usize,
        in_features: usize,
        scale: f32,
        bias: f32,
    ) {
        assert!(in_features.is_multiple_of(8));
        let words_per_row = in_features / 8;
        let groups_per_row = 1;

        let weight_start = self.payload.len();
        for index in 0..(out_features * words_per_row) {
            let word = if index.is_multiple_of(2) {
                0x7654_3210_u32
            } else {
                0xfedc_ba98_u32
            };
            self.payload.extend_from_slice(&word.to_le_bytes());
        }
        let weight_end = self.payload.len();

        let scales_start = self.payload.len();
        for _ in 0..(out_features * groups_per_row) {
            self.payload
                .extend_from_slice(&bf16_bits(scale).to_le_bytes());
        }
        let scales_end = self.payload.len();

        let biases_start = self.payload.len();
        for _ in 0..(out_features * groups_per_row) {
            self.payload
                .extend_from_slice(&bf16_bits(bias).to_le_bytes());
        }
        let biases_end = self.payload.len();

        self.header.insert(
            format!("{base_name}.weight"),
            serde_json::json!({
                "dtype": "U32",
                "shape": [out_features, words_per_row],
                "data_offsets": [weight_start, weight_end],
            }),
        );
        self.header.insert(
            format!("{base_name}.scales"),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [out_features, groups_per_row],
                "data_offsets": [scales_start, scales_end],
            }),
        );
        self.header.insert(
            format!("{base_name}.biases"),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [out_features, groups_per_row],
                "data_offsets": [biases_start, biases_end],
            }),
        );
    }

    fn push_dense(&mut self, name: &str, dtype: SafeTensorDType, shape: &[usize], values: &[f32]) {
        let element_count = shape.iter().product::<usize>();
        assert_eq!(element_count, values.len());
        let start = self.payload.len();
        match dtype {
            SafeTensorDType::BF16 => {
                for value in values {
                    self.payload
                        .extend_from_slice(&bf16_bits(*value).to_le_bytes());
                }
            }
            SafeTensorDType::F32 => {
                for value in values {
                    self.payload.extend_from_slice(&value.to_le_bytes());
                }
            }
            SafeTensorDType::U32 => panic!("dense helper does not write U32 tensors"),
        }
        let end = self.payload.len();
        self.header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": format!("{:?}", dtype),
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    fn write_temp(self, label: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        path.push(format!(
            "ironspark_{label}_{}_{}.safetensors",
            std::process::id(),
            unique
        ));

        let header_json = serde_json::Value::Object(self.header).to_string();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header_json.as_bytes());
        bytes.extend_from_slice(&self.payload);
        fs::write(&path, bytes).expect("write temp safetensors");
        path
    }
}

fn bf16_bits(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn write_temp_shard_index(shards: &[&PathBuf], label: &str) -> PathBuf {
    let mut weight_map = serde_json::Map::new();
    for shard in shards {
        let bytes = fs::read(shard).expect("read temp shard");
        let mut header_len_bytes = [0_u8; 8];
        header_len_bytes.copy_from_slice(&bytes[..8]);
        let header_len = u64::from_le_bytes(header_len_bytes) as usize;
        let header_json = std::str::from_utf8(&bytes[8..8 + header_len]).expect("header utf8");
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(header_json).expect("parse temp shard header");
        let shard_name = shard
            .file_name()
            .expect("shard file name")
            .to_string_lossy()
            .to_string();
        for name in header.keys() {
            if name != "__metadata__" {
                weight_map.insert(name.clone(), serde_json::Value::String(shard_name.clone()));
            }
        }
    }
    let index = serde_json::json!({
        "metadata": {"total_size": 0},
        "weight_map": weight_map,
    });
    let mut path = std::env::temp_dir();
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    path.push(format!(
        "ironspark_{label}_{}_{}.index.json",
        std::process::id(),
        unique
    ));
    fs::write(&path, index.to_string()).expect("write temp shard index");
    path
}
