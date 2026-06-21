use ironspark_qwen::config::QwenMlxConfig;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ironspark_qwen::loader::{
    load_mlx_dense_tensor_by_name, load_mlx_q4_affine_tensor,
    load_qwen_mlx_full_attention_layer_dense_weights, load_qwen_mlx_full_attention_layer_q4,
    load_qwen_mlx_linear_attention_layer_dense_weights,
    load_qwen_mlx_linear_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_linear_attention_layer_q4, load_qwen_mlx_linear_attention_layer_q4_from_shards,
    unpack_mlx_q4_word, validate_mlx_q4_affine_triplet, MlxQ4NibbleOrder, SafeTensorDType,
    SafeTensorsHeader, SafeTensorsShardSet,
};

#[test]
fn parses_qwen_mlx_config_quantization_and_text_shape() {
    let config = QwenMlxConfig::from_json_str(QWEN_CONFIG_JSON).expect("parse config");

    assert_eq!(config.model_type, "qwen3_5");
    assert_eq!(config.quantization.bits, 4);
    assert_eq!(config.quantization.group_size, 64);
    assert_eq!(config.quantization.mode, "affine");
    assert_eq!(config.text_config.hidden_size, 2560);
    assert_eq!(config.text_config.intermediate_size, 9216);
    assert_eq!(config.text_config.head_dim, 256);
    assert_eq!(config.text_config.num_attention_heads, 16);
    assert_eq!(config.text_config.num_key_value_heads, 4);
    assert_eq!(config.text_config.linear_key_head_dim, 128);
    assert_eq!(config.text_config.linear_value_head_dim, 128);
    assert_eq!(config.text_config.linear_num_key_heads, 16);
    assert_eq!(config.text_config.linear_num_value_heads, 32);
    assert_eq!(config.text_config.linear_conv_kernel_dim, 4);
    assert_eq!(config.text_config.partial_rotary_factor, 0.25);
    assert_eq!(config.text_config.rms_norm_eps, 1.0e-6);
    assert_eq!(config.text_config.rope_theta, 10_000_000.0);
    assert_eq!(config.text_config.num_hidden_layers, 32);
    assert_eq!(config.text_config.vocab_size, 248320);
    assert_eq!(config.text_config.layer_types[3], "full_attention");
}

#[test]
fn parses_qwen_mlx_config_rope_parameters() {
    let config =
        QwenMlxConfig::from_json_str(QWEN_CONFIG_ROPE_PARAMETERS_JSON).expect("parse config");

    assert_eq!(config.text_config.partial_rotary_factor, 0.25);
    assert_eq!(config.text_config.rope_theta, 10_000_000.0);
}

#[test]
fn validates_real_mlx_q4_triplet_metadata_shape() {
    let config = QwenMlxConfig::from_json_str(QWEN_CONFIG_JSON).expect("parse config");
    let header = SafeTensorsHeader::from_json_str(SAFETENSORS_HEADER_JSON).expect("parse header");

    let metadata = validate_mlx_q4_affine_triplet(
        &header,
        "language_model.model.layers.3.mlp.gate_proj",
        config.text_config.intermediate_size,
        config.text_config.hidden_size,
        config.quantization.group_size,
        config.quantization.bits,
    )
    .expect("validate gate projection");

    assert_eq!(
        metadata.base_name,
        "language_model.model.layers.3.mlp.gate_proj"
    );
    assert_eq!(metadata.out_features, 9216);
    assert_eq!(metadata.in_features, 2560);
    assert_eq!(metadata.weight_words_per_row, 320);
    assert_eq!(metadata.groups_per_row, 40);
    assert_eq!(metadata.weight_dtype, SafeTensorDType::U32);
    assert_eq!(metadata.scales_dtype, SafeTensorDType::BF16);
    assert_eq!(metadata.biases_dtype, SafeTensorDType::BF16);
    assert_eq!(
        metadata.nibble_order,
        MlxQ4NibbleOrder::LeastSignificantFirst
    );
}

#[test]
fn validates_mlp_down_projection_with_larger_input_dimension() {
    let config = QwenMlxConfig::from_json_str(QWEN_CONFIG_JSON).expect("parse config");
    let header = SafeTensorsHeader::from_json_str(SAFETENSORS_HEADER_JSON).expect("parse header");

    let metadata = validate_mlx_q4_affine_triplet(
        &header,
        "language_model.model.layers.3.mlp.down_proj",
        config.text_config.hidden_size,
        config.text_config.intermediate_size,
        config.quantization.group_size,
        config.quantization.bits,
    )
    .expect("validate down projection");

    assert_eq!(metadata.out_features, 2560);
    assert_eq!(metadata.in_features, 9216);
    assert_eq!(metadata.weight_words_per_row, 1152);
    assert_eq!(metadata.groups_per_row, 144);
}

#[test]
fn rejects_missing_q4_metadata_tensor() {
    let header =
        SafeTensorsHeader::from_json_str(SAFETENSORS_HEADER_WITHOUT_BIASES).expect("parse header");

    let error = validate_mlx_q4_affine_triplet(
        &header,
        "language_model.model.layers.3.mlp.gate_proj",
        9216,
        2560,
        64,
        4,
    )
    .expect_err("missing biases should fail");

    assert!(
        error.to_string().contains(
            "missing safetensors tensor language_model.model.layers.3.mlp.gate_proj.biases"
        ),
        "unexpected error: {error}"
    );
}

#[test]
fn rejects_unpacked_weight_shape_for_mlx_q4_tensor() {
    let header = SafeTensorsHeader::from_json_str(SAFETENSORS_HEADER_UNPACKED_WEIGHT_SHAPE)
        .expect("parse header");

    let error = validate_mlx_q4_affine_triplet(
        &header,
        "language_model.model.layers.3.mlp.gate_proj",
        9216,
        2560,
        64,
        4,
    )
    .expect_err("unpacked weight shape should fail");

    assert!(
        error.to_string().contains("weight shape"),
        "unexpected error: {error}"
    );
}

#[test]
fn decodes_mlx_q4_word_least_significant_nibble_first() {
    assert_eq!(unpack_mlx_q4_word(0x7654_3210), [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(
        unpack_mlx_q4_word(0xfedc_ba98),
        [8, 9, 10, 11, 12, 13, 14, 15]
    );
}

#[test]
fn parses_safetensors_header_from_file_prefix() {
    let header_json = SAFETENSORS_HEADER_JSON.as_bytes();
    let mut prefix = Vec::with_capacity(8 + header_json.len());
    prefix.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    prefix.extend_from_slice(header_json);

    let header = SafeTensorsHeader::from_safetensors_prefix(&prefix).expect("parse prefix");

    assert_eq!(header.tensor_count(), 6);
    assert!(header.contains_tensor("language_model.model.layers.3.mlp.gate_proj.weight"));
}

#[test]
fn loads_q4_affine_tensor_from_safetensors_payload_ranges() {
    let path = write_temp_safetensors_file(
        MINIMAL_Q4_HEADER_JSON,
        &minimal_q4_payload_bytes(),
        "minimal_q4",
    );
    let header = SafeTensorsHeader::from_safetensors_file(&path).expect("parse header from file");
    let metadata =
        validate_mlx_q4_affine_triplet(&header, "test.linear", 2, 8, 8, 4).expect("metadata");

    let weight = load_mlx_q4_affine_tensor(&path, &header, &metadata, 8).expect("load q4 weight");

    assert_eq!(weight.out_features(), 2);
    assert_eq!(weight.in_features(), 8);
    assert_eq!(weight.group_size(), 8);
    assert_eq!(
        weight.packed_values(),
        &[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]
    );
    assert_close(
        &weight.dequantize_f32().expect("dequantize"),
        &[
            -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, //
            17.0, 19.0, 21.0, 23.0, 25.0, 27.0, 29.0, 31.0,
        ],
        1.0e-6,
    );

    fs::remove_file(path).expect("remove temp safetensors");
}

#[test]
fn loads_full_attention_layer_q4_weights_from_safetensors_ranges() {
    let specs = [
        MiniQ4TensorSpec::new(
            "language_model.model.layers.3.self_attn.q_proj",
            2,
            8,
            0.5,
            -1.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.3.self_attn.k_proj",
            1,
            8,
            0.25,
            0.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.3.self_attn.v_proj",
            1,
            8,
            0.25,
            0.5,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.3.self_attn.o_proj",
            2,
            8,
            1.0,
            0.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.3.mlp.gate_proj",
            3,
            8,
            0.5,
            0.0,
        ),
        MiniQ4TensorSpec::new("language_model.model.layers.3.mlp.up_proj", 3, 8, 0.5, 1.0),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.3.mlp.down_proj",
            2,
            8,
            2.0,
            -1.0,
        ),
    ];
    let (header_json, payload) = build_mini_q4_safetensors(&specs, 8);
    let path = write_temp_safetensors_file(&header_json, &payload, "full_layer_q4");
    let header = SafeTensorsHeader::from_safetensors_file(&path).expect("parse header from file");

    let layer =
        load_qwen_mlx_full_attention_layer_q4(&path, &header, 3, 8, 4).expect("load full layer");

    assert_eq!(layer.layer_index, 3);
    assert_eq!(
        layer.q_proj.metadata.base_name,
        "language_model.model.layers.3.self_attn.q_proj"
    );
    assert_eq!(layer.q_proj.matrix.out_features(), 2);
    assert_eq!(layer.k_proj.matrix.out_features(), 1);
    assert_eq!(layer.v_proj.matrix.out_features(), 1);
    assert_eq!(layer.o_proj.matrix.out_features(), 2);
    assert_eq!(layer.mlp.gate_proj.matrix.out_features(), 3);
    assert_eq!(layer.mlp.up_proj.matrix.out_features(), 3);
    assert_eq!(layer.mlp.down_proj.matrix.out_features(), 2);
    assert_eq!(
        layer.q_proj.matrix.packed_values(),
        &[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]
    );

    fs::remove_file(path).expect("remove temp safetensors");
}

#[test]
fn loads_linear_attention_layer_q4_weights_from_safetensors_ranges() {
    let specs = [
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.linear_attn.in_proj_qkv",
            2,
            8,
            0.5,
            -1.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.linear_attn.in_proj_z",
            2,
            8,
            0.25,
            0.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.linear_attn.in_proj_a",
            1,
            8,
            1.0,
            0.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.linear_attn.in_proj_b",
            1,
            8,
            1.0,
            1.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.linear_attn.out_proj",
            2,
            8,
            0.5,
            0.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.mlp.gate_proj",
            3,
            8,
            0.5,
            0.0,
        ),
        MiniQ4TensorSpec::new("language_model.model.layers.0.mlp.up_proj", 3, 8, 0.5, 1.0),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.mlp.down_proj",
            2,
            8,
            2.0,
            -1.0,
        ),
    ];
    let (header_json, payload) = build_mini_q4_safetensors(&specs, 8);
    let path = write_temp_safetensors_file(&header_json, &payload, "linear_layer_q4");
    let header = SafeTensorsHeader::from_safetensors_file(&path).expect("parse header from file");

    let layer = load_qwen_mlx_linear_attention_layer_q4(&path, &header, 0, 8, 4)
        .expect("load linear layer");

    assert_eq!(layer.layer_index, 0);
    assert_eq!(
        layer.in_proj_qkv.metadata.base_name,
        "language_model.model.layers.0.linear_attn.in_proj_qkv"
    );
    assert_eq!(layer.in_proj_qkv.matrix.out_features(), 2);
    assert_eq!(layer.in_proj_z.matrix.out_features(), 2);
    assert_eq!(layer.in_proj_a.matrix.out_features(), 1);
    assert_eq!(layer.in_proj_b.matrix.out_features(), 1);
    assert_eq!(layer.out_proj.matrix.out_features(), 2);
    assert_eq!(layer.mlp.gate_proj.matrix.out_features(), 3);
    assert_eq!(layer.mlp.up_proj.matrix.out_features(), 3);
    assert_eq!(layer.mlp.down_proj.matrix.out_features(), 2);

    fs::remove_file(path).expect("remove temp safetensors");
}

#[test]
fn loads_linear_attention_layer_q4_weights_from_sharded_index() {
    let attention_specs = [
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.linear_attn.in_proj_qkv",
            2,
            8,
            0.5,
            -1.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.linear_attn.in_proj_z",
            2,
            8,
            0.25,
            0.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.linear_attn.in_proj_a",
            1,
            8,
            1.0,
            0.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.linear_attn.in_proj_b",
            1,
            8,
            1.0,
            1.0,
        ),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.linear_attn.out_proj",
            2,
            8,
            0.5,
            0.0,
        ),
    ];
    let mlp_specs = [
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.mlp.gate_proj",
            3,
            8,
            0.5,
            0.0,
        ),
        MiniQ4TensorSpec::new("language_model.model.layers.0.mlp.up_proj", 3, 8, 0.5, 1.0),
        MiniQ4TensorSpec::new(
            "language_model.model.layers.0.mlp.down_proj",
            2,
            8,
            2.0,
            -1.0,
        ),
    ];
    let (attention_header_json, attention_payload) = build_mini_q4_safetensors(&attention_specs, 8);
    let (mlp_header_json, mlp_payload) = build_mini_q4_safetensors(&mlp_specs, 8);
    let shard_a = write_temp_safetensors_file(&attention_header_json, &attention_payload, "q4_a");
    let shard_b = write_temp_safetensors_file(&mlp_header_json, &mlp_payload, "q4_b");
    let index_path = write_temp_shard_index(&[&shard_a, &shard_b], "q4_index");
    let shards = SafeTensorsShardSet::from_index_file(&index_path).expect("load shard set");

    let layer = load_qwen_mlx_linear_attention_layer_q4_from_shards(&shards, 0, 8, 4)
        .expect("load sharded linear layer q4");

    assert_eq!(layer.layer_index, 0);
    assert_eq!(layer.in_proj_qkv.matrix.out_features(), 2);
    assert_eq!(layer.in_proj_z.matrix.out_features(), 2);
    assert_eq!(layer.mlp.gate_proj.matrix.out_features(), 3);
    assert_eq!(layer.mlp.down_proj.matrix.out_features(), 2);

    fs::remove_file(index_path).expect("remove temp index");
    fs::remove_file(shard_a).expect("remove temp shard a");
    fs::remove_file(shard_b).expect("remove temp shard b");
}

#[test]
fn loads_dense_bf16_and_f32_tensors_from_safetensors_ranges() {
    let specs = [
        MiniDenseTensorSpec::new("test.bf16", SafeTensorDType::BF16, &[3], &[1.0, -2.0, 0.5]),
        MiniDenseTensorSpec::new("test.f32", SafeTensorDType::F32, &[2], &[3.25, -4.5]),
    ];
    let (header_json, payload) = build_mini_dense_safetensors(&specs);
    let path = write_temp_safetensors_file(&header_json, &payload, "dense");
    let header = SafeTensorsHeader::from_safetensors_file(&path).expect("parse header");

    let bf16 = load_mlx_dense_tensor_by_name(&path, &header, "test.bf16", SafeTensorDType::BF16)
        .expect("load bf16 tensor");
    let f32 = load_mlx_dense_tensor_by_name(&path, &header, "test.f32", SafeTensorDType::F32)
        .expect("load f32 tensor");

    assert_eq!(bf16.metadata.name, "test.bf16");
    assert_eq!(bf16.metadata.shape, vec![3]);
    assert_eq!(bf16.metadata.dtype, SafeTensorDType::BF16);
    assert_close(&bf16.values, &[1.0, -2.0, 0.5], 1.0e-6);
    assert_eq!(f32.metadata.name, "test.f32");
    assert_eq!(f32.metadata.shape, vec![2]);
    assert_eq!(f32.metadata.dtype, SafeTensorDType::F32);
    assert_close(&f32.values, &[3.25, -4.5], 1.0e-6);

    fs::remove_file(path).expect("remove temp safetensors");
}

#[test]
fn loads_full_attention_layer_dense_weights_from_safetensors_ranges() {
    let specs = [
        MiniDenseTensorSpec::new(
            "language_model.model.layers.3.input_layernorm.weight",
            SafeTensorDType::BF16,
            &[4],
            &[1.0, 1.5, 2.0, 2.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.3.post_attention_layernorm.weight",
            SafeTensorDType::BF16,
            &[4],
            &[3.0, 3.5, 4.0, 4.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.3.self_attn.q_norm.weight",
            SafeTensorDType::BF16,
            &[2],
            &[0.25, 0.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.3.self_attn.k_norm.weight",
            SafeTensorDType::BF16,
            &[2],
            &[0.75, 1.0],
        ),
    ];
    let (header_json, payload) = build_mini_dense_safetensors(&specs);
    let path = write_temp_safetensors_file(&header_json, &payload, "full_dense");
    let header = SafeTensorsHeader::from_safetensors_file(&path).expect("parse header");

    let dense =
        load_qwen_mlx_full_attention_layer_dense_weights(&path, &header, 3).expect("load dense");

    assert_eq!(dense.layer_index, 3);
    assert_eq!(
        dense.input_layernorm_weight.metadata.name,
        "language_model.model.layers.3.input_layernorm.weight"
    );
    assert_eq!(dense.input_layernorm_weight.metadata.shape, vec![4]);
    assert_close(
        &dense.post_attention_layernorm_weight.values,
        &[3.0, 3.5, 4.0, 4.5],
        1.0e-6,
    );
    assert_close(&dense.q_norm_weight.values, &[0.25, 0.5], 1.0e-6);
    assert_close(&dense.k_norm_weight.values, &[0.75, 1.0], 1.0e-6);

    fs::remove_file(path).expect("remove temp safetensors");
}

#[test]
fn loads_linear_attention_layer_dense_weights_from_safetensors_ranges() {
    let specs = [
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.input_layernorm.weight",
            SafeTensorDType::BF16,
            &[4],
            &[1.0, 1.5, 2.0, 2.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.post_attention_layernorm.weight",
            SafeTensorDType::BF16,
            &[4],
            &[3.0, 3.5, 4.0, 4.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.A_log",
            SafeTensorDType::F32,
            &[2],
            &[0.125, -0.25],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.conv1d.weight",
            SafeTensorDType::BF16,
            &[2, 4, 1],
            &[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.dt_bias",
            SafeTensorDType::BF16,
            &[2],
            &[2.0, 2.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.norm.weight",
            SafeTensorDType::BF16,
            &[2],
            &[3.0, 3.5],
        ),
    ];
    let (header_json, payload) = build_mini_dense_safetensors(&specs);
    let path = write_temp_safetensors_file(&header_json, &payload, "linear_dense");
    let header = SafeTensorsHeader::from_safetensors_file(&path).expect("parse header");

    let dense =
        load_qwen_mlx_linear_attention_layer_dense_weights(&path, &header, 0).expect("load dense");

    assert_eq!(dense.layer_index, 0);
    assert_eq!(dense.a_log.metadata.dtype, SafeTensorDType::F32);
    assert_close(&dense.a_log.values, &[0.125, -0.25], 1.0e-6);
    assert_eq!(dense.conv1d_weight.metadata.shape, vec![2, 4, 1]);
    assert_close(
        &dense.conv1d_weight.values,
        &[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        1.0e-6,
    );
    assert_close(&dense.dt_bias.values, &[2.0, 2.5], 1.0e-6);
    assert_close(&dense.linear_attn_norm_weight.values, &[3.0, 3.5], 1.0e-6);

    fs::remove_file(path).expect("remove temp safetensors");
}

#[test]
fn loads_linear_attention_layer_dense_weights_with_bf16_a_log() {
    let specs = [
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.input_layernorm.weight",
            SafeTensorDType::BF16,
            &[4],
            &[1.0, 1.5, 2.0, 2.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.post_attention_layernorm.weight",
            SafeTensorDType::BF16,
            &[4],
            &[3.0, 3.5, 4.0, 4.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.A_log",
            SafeTensorDType::BF16,
            &[2],
            &[0.125, -0.25],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.conv1d.weight",
            SafeTensorDType::BF16,
            &[2, 4, 1],
            &[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.dt_bias",
            SafeTensorDType::BF16,
            &[2],
            &[2.0, 2.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.norm.weight",
            SafeTensorDType::BF16,
            &[2],
            &[3.0, 3.5],
        ),
    ];
    let (header_json, payload) = build_mini_dense_safetensors(&specs);
    let path = write_temp_safetensors_file(&header_json, &payload, "linear_dense_bf16_a_log");
    let header = SafeTensorsHeader::from_safetensors_file(&path).expect("parse header");

    let dense =
        load_qwen_mlx_linear_attention_layer_dense_weights(&path, &header, 0).expect("load dense");

    assert_eq!(dense.a_log.metadata.dtype, SafeTensorDType::BF16);
    assert_close(&dense.a_log.values, &[0.125, -0.25], 1.0e-6);

    fs::remove_file(path).expect("remove temp safetensors");
}

#[test]
fn loads_linear_attention_layer_dense_weights_from_sharded_index() {
    let norm_specs = [
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.input_layernorm.weight",
            SafeTensorDType::BF16,
            &[4],
            &[1.0, 1.5, 2.0, 2.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.post_attention_layernorm.weight",
            SafeTensorDType::BF16,
            &[4],
            &[3.0, 3.5, 4.0, 4.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.A_log",
            SafeTensorDType::BF16,
            &[2],
            &[0.125, -0.25],
        ),
    ];
    let conv_specs = [
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.conv1d.weight",
            SafeTensorDType::BF16,
            &[2, 4, 1],
            &[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.dt_bias",
            SafeTensorDType::BF16,
            &[2],
            &[2.0, 2.5],
        ),
        MiniDenseTensorSpec::new(
            "language_model.model.layers.0.linear_attn.norm.weight",
            SafeTensorDType::BF16,
            &[2],
            &[3.0, 3.5],
        ),
    ];
    let (norm_header_json, norm_payload) = build_mini_dense_safetensors(&norm_specs);
    let (conv_header_json, conv_payload) = build_mini_dense_safetensors(&conv_specs);
    let shard_a = write_temp_safetensors_file(&norm_header_json, &norm_payload, "dense_a");
    let shard_b = write_temp_safetensors_file(&conv_header_json, &conv_payload, "dense_b");
    let index_path = write_temp_shard_index(&[&shard_a, &shard_b], "dense_index");
    let shards = SafeTensorsShardSet::from_index_file(&index_path).expect("load shard set");

    let dense = load_qwen_mlx_linear_attention_layer_dense_weights_from_shards(&shards, 0)
        .expect("load sharded dense");

    assert_eq!(dense.layer_index, 0);
    assert_eq!(dense.a_log.metadata.dtype, SafeTensorDType::BF16);
    assert_close(&dense.a_log.values, &[0.125, -0.25], 1.0e-6);
    assert_eq!(dense.conv1d_weight.metadata.shape, vec![2, 4, 1]);
    assert_close(&dense.dt_bias.values, &[2.0, 2.5], 1.0e-6);
    assert_close(&dense.linear_attn_norm_weight.values, &[3.0, 3.5], 1.0e-6);

    fs::remove_file(index_path).expect("remove temp index");
    fs::remove_file(shard_a).expect("remove temp shard a");
    fs::remove_file(shard_b).expect("remove temp shard b");
}

const QWEN_CONFIG_JSON: &str = r#"{
  "model_type": "qwen3_5",
  "architectures": ["Qwen3_5ForConditionalGeneration"],
  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
  "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
  "text_config": {
    "hidden_size": 2560,
    "intermediate_size": 9216,
    "head_dim": 256,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_conv_kernel_dim": 4,
    "num_hidden_layers": 32,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000000,
    "vocab_size": 248320,
    "layer_types": [
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention"
    ]
  }
}"#;

const QWEN_CONFIG_ROPE_PARAMETERS_JSON: &str = r#"{
  "model_type": "qwen3_5",
  "architectures": ["Qwen3_5ForConditionalGeneration"],
  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
  "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
  "text_config": {
    "hidden_size": 2560,
    "intermediate_size": 9216,
    "head_dim": 256,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_conv_kernel_dim": 4,
    "num_hidden_layers": 32,
    "rms_norm_eps": 1e-6,
    "vocab_size": 248320,
    "layer_types": [
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention"
    ],
    "rope_parameters": {
      "rope_type": "default",
      "rope_theta": 10000000,
      "partial_rotary_factor": 0.25
    }
  }
}"#;

const SAFETENSORS_HEADER_JSON: &str = r#"{
  "language_model.model.layers.3.mlp.gate_proj.weight": {
    "dtype": "U32",
    "shape": [9216, 320],
    "data_offsets": [0, 11796480]
  },
  "language_model.model.layers.3.mlp.gate_proj.scales": {
    "dtype": "BF16",
    "shape": [9216, 40],
    "data_offsets": [11796480, 12533760]
  },
  "language_model.model.layers.3.mlp.gate_proj.biases": {
    "dtype": "BF16",
    "shape": [9216, 40],
    "data_offsets": [12533760, 13271040]
  },
  "language_model.model.layers.3.mlp.down_proj.weight": {
    "dtype": "U32",
    "shape": [2560, 1152],
    "data_offsets": [13271040, 25067520]
  },
  "language_model.model.layers.3.mlp.down_proj.scales": {
    "dtype": "BF16",
    "shape": [2560, 144],
    "data_offsets": [25067520, 25804800]
  },
  "language_model.model.layers.3.mlp.down_proj.biases": {
    "dtype": "BF16",
    "shape": [2560, 144],
    "data_offsets": [25804800, 26542080]
  }
}"#;

const SAFETENSORS_HEADER_WITHOUT_BIASES: &str = r#"{
  "language_model.model.layers.3.mlp.gate_proj.weight": {
    "dtype": "U32",
    "shape": [9216, 320],
    "data_offsets": [0, 11796480]
  },
  "language_model.model.layers.3.mlp.gate_proj.scales": {
    "dtype": "BF16",
    "shape": [9216, 40],
    "data_offsets": [11796480, 12533760]
  }
}"#;

const SAFETENSORS_HEADER_UNPACKED_WEIGHT_SHAPE: &str = r#"{
  "language_model.model.layers.3.mlp.gate_proj.weight": {
    "dtype": "U32",
    "shape": [9216, 2560],
    "data_offsets": [0, 94371840]
  },
  "language_model.model.layers.3.mlp.gate_proj.scales": {
    "dtype": "BF16",
    "shape": [9216, 40],
    "data_offsets": [94371840, 95109120]
  },
  "language_model.model.layers.3.mlp.gate_proj.biases": {
    "dtype": "BF16",
    "shape": [9216, 40],
    "data_offsets": [95109120, 95846400]
  }
}"#;

const MINIMAL_Q4_HEADER_JSON: &str = r#"{
  "test.linear.weight": {
    "dtype": "U32",
    "shape": [2, 1],
    "data_offsets": [0, 8]
  },
  "test.linear.scales": {
    "dtype": "BF16",
    "shape": [2, 1],
    "data_offsets": [8, 12]
  },
  "test.linear.biases": {
    "dtype": "BF16",
    "shape": [2, 1],
    "data_offsets": [12, 16]
  }
}"#;

fn minimal_q4_payload_bytes() -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&0x7654_3210_u32.to_le_bytes());
    payload.extend_from_slice(&0xfedc_ba98_u32.to_le_bytes());
    payload.extend_from_slice(&bf16_bits(0.5).to_le_bytes());
    payload.extend_from_slice(&bf16_bits(2.0).to_le_bytes());
    payload.extend_from_slice(&bf16_bits(-1.0).to_le_bytes());
    payload.extend_from_slice(&bf16_bits(1.0).to_le_bytes());
    payload
}

fn bf16_bits(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn write_temp_safetensors_file(header_json: &str, payload: &[u8], label: &str) -> PathBuf {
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

    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header_json.as_bytes());
    bytes.extend_from_slice(payload);
    fs::write(&path, bytes).expect("write temp safetensors");
    path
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

#[derive(Clone, Copy, Debug)]
struct MiniQ4TensorSpec {
    base_name: &'static str,
    out_features: usize,
    in_features: usize,
    scale: f32,
    bias: f32,
}

impl MiniQ4TensorSpec {
    const fn new(
        base_name: &'static str,
        out_features: usize,
        in_features: usize,
        scale: f32,
        bias: f32,
    ) -> Self {
        Self {
            base_name,
            out_features,
            in_features,
            scale,
            bias,
        }
    }
}

fn build_mini_q4_safetensors(specs: &[MiniQ4TensorSpec], group_size: usize) -> (String, Vec<u8>) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();

    for spec in specs {
        assert!(spec.in_features.is_multiple_of(8));
        assert!(spec.in_features.is_multiple_of(group_size));
        let words_per_row = spec.in_features / 8;
        let groups_per_row = spec.in_features / group_size;

        let weight_start = payload.len();
        for index in 0..(spec.out_features * words_per_row) {
            let word = if index.is_multiple_of(2) {
                0x7654_3210_u32
            } else {
                0xfedc_ba98_u32
            };
            payload.extend_from_slice(&word.to_le_bytes());
        }
        let weight_end = payload.len();

        let scales_start = payload.len();
        for _ in 0..(spec.out_features * groups_per_row) {
            payload.extend_from_slice(&bf16_bits(spec.scale).to_le_bytes());
        }
        let scales_end = payload.len();

        let biases_start = payload.len();
        for _ in 0..(spec.out_features * groups_per_row) {
            payload.extend_from_slice(&bf16_bits(spec.bias).to_le_bytes());
        }
        let biases_end = payload.len();

        header.insert(
            format!("{}.weight", spec.base_name),
            serde_json::json!({
                "dtype": "U32",
                "shape": [spec.out_features, words_per_row],
                "data_offsets": [weight_start, weight_end],
            }),
        );
        header.insert(
            format!("{}.scales", spec.base_name),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [spec.out_features, groups_per_row],
                "data_offsets": [scales_start, scales_end],
            }),
        );
        header.insert(
            format!("{}.biases", spec.base_name),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [spec.out_features, groups_per_row],
                "data_offsets": [biases_start, biases_end],
            }),
        );
    }

    (serde_json::Value::Object(header).to_string(), payload)
}

#[derive(Clone, Copy, Debug)]
struct MiniDenseTensorSpec<'a> {
    name: &'static str,
    dtype: SafeTensorDType,
    shape: &'static [usize],
    values: &'a [f32],
}

impl<'a> MiniDenseTensorSpec<'a> {
    const fn new(
        name: &'static str,
        dtype: SafeTensorDType,
        shape: &'static [usize],
        values: &'a [f32],
    ) -> Self {
        Self {
            name,
            dtype,
            shape,
            values,
        }
    }
}

fn build_mini_dense_safetensors(specs: &[MiniDenseTensorSpec<'_>]) -> (String, Vec<u8>) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();

    for spec in specs {
        let element_count = spec.shape.iter().product::<usize>();
        assert_eq!(element_count, spec.values.len());
        let start = payload.len();
        match spec.dtype {
            SafeTensorDType::BF16 => {
                for value in spec.values {
                    payload.extend_from_slice(&bf16_bits(*value).to_le_bytes());
                }
            }
            SafeTensorDType::F32 => {
                for value in spec.values {
                    payload.extend_from_slice(&value.to_le_bytes());
                }
            }
            SafeTensorDType::U32 => panic!("dense helper does not write U32 tensors"),
        }
        let end = payload.len();
        header.insert(
            spec.name.to_string(),
            serde_json::json!({
                "dtype": format!("{:?}", spec.dtype),
                "shape": spec.shape,
                "data_offsets": [start, end],
            }),
        );
    }

    (serde_json::Value::Object(header).to_string(), payload)
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "mismatch at {index}: expected {expected}, got {actual}"
        );
    }
}
