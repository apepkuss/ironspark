use ironspark_qwen::config::QwenTextConfig;
use ironspark_qwen::forward::{
    qwen_full_attention_context_metal_fused, qwen_full_attention_context_reference,
    qwen_full_attention_decode_context_metal_cached,
    qwen_full_attention_decode_context_metal_fused, qwen_full_attention_decode_context_reference,
    qwen_full_attention_metal_fused, qwen_full_attention_metal_fused_tensor,
    qwen_full_attention_output_metal_fused, qwen_full_attention_output_reference,
    qwen_full_attention_prelude_metal_fused, qwen_full_attention_prelude_reference,
    qwen_full_attention_reference, qwen_full_attention_residual_metal_fused,
    qwen_full_attention_residual_reference, qwen_full_attention_transformer_block_metal_fused,
    qwen_full_attention_transformer_block_reference, qwen_linear_attention_metal_fused,
    qwen_linear_attention_qkv_conv_metal_fused, qwen_linear_attention_reference,
    qwen_mlp_metal_fused, qwen_mlp_reference, qwen_post_attention_mlp_residual_metal_fused,
    qwen_post_attention_mlp_residual_reference, QwenFullAttentionConfig, QwenFullAttentionPrelude,
    QwenLinearAttentionConfig,
};
use ironspark_qwen::kv_cache::{QwenFullAttentionKvCache, QwenFullAttentionMetalKvCache};
use ironspark_qwen::loader::{
    LoadedMlxDenseTensor, LoadedMlxQ4AffineTensor, MlxDenseTensorMetadata,
    MlxQ4AffineTensorMetadata, MlxQ4NibbleOrder, QwenMlxFullAttentionLayerDenseWeights,
    QwenMlxFullAttentionLayerQ4Weights, QwenMlxLinearAttentionLayerDenseWeights,
    QwenMlxLinearAttentionLayerQ4Weights, QwenMlxMlpQ4Weights, SafeTensorDType,
};
use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::quant::Q4AffineMatrix;

#[test]
fn qwen_mlp_reference_applies_silu_gate_up_and_down_projection() {
    let mlp = identity_mlp(8);
    let input = [1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.5];

    let actual = qwen_mlp_reference(&input, &mlp).expect("mlp forward");

    let expected = input.map(|value| silu(value) * value);
    assert_close(&actual, &expected, 1.0e-6);
}

#[test]
fn qwen_post_attention_mlp_residual_reference_applies_norm_mlp_and_residual() {
    let mlp = identity_mlp(8);
    let norm_weight = dense_tensor(
        "language_model.model.layers.0.post_attention_layernorm.weight",
        &[8],
        &[1.0, 0.5, 1.5, 2.0, -1.0, 0.75, -0.5, 1.25],
    );
    let input = [1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.5];
    let epsilon = 1.0e-5_f32;

    let actual = qwen_post_attention_mlp_residual_reference(&input, &norm_weight, &mlp, epsilon)
        .expect("post attention mlp residual");

    let normed = reference_rms_norm(&input, &norm_weight.values, 8, epsilon);
    let mlp_output = normed
        .iter()
        .map(|value| silu(*value) * value)
        .collect::<Vec<_>>();
    let expected = input
        .iter()
        .zip(mlp_output.iter())
        .map(|(residual, mlp)| residual + mlp)
        .collect::<Vec<_>>();
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_mlp_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let mlp = identity_mlp(8);
    let input = [
        1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.5, //
        0.125, -0.375, 1.25, -2.25, 3.5, -4.0, 0.0, 1.75,
    ];

    let actual = qwen_mlp_metal_fused(&runtime, &input, &mlp).expect("fused mlp forward");
    let expected = qwen_mlp_reference(&input, &mlp).expect("reference mlp forward");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_post_attention_mlp_residual_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let mlp = identity_mlp(8);
    let norm_weight = dense_tensor(
        "language_model.model.layers.0.post_attention_layernorm.weight",
        &[8],
        &[1.0, 0.5, 1.5, 2.0, -1.0, 0.75, -0.5, 1.25],
    );
    let input = [
        1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.5, //
        0.125, -0.375, 1.25, -2.25, 3.5, -4.0, 0.0, 1.75,
    ];
    let epsilon = 1.0e-5_f32;

    let actual =
        qwen_post_attention_mlp_residual_metal_fused(&runtime, &input, &norm_weight, &mlp, epsilon)
            .expect("fused post attention mlp residual");
    let expected = qwen_post_attention_mlp_residual_reference(&input, &norm_weight, &mlp, epsilon)
        .expect("reference post attention mlp residual");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_full_attention_prelude_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_full_attention_q4();
    let dense = mini_full_attention_dense();
    let input = [
        1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.5, //
        0.125, -0.375, 1.25, -2.25, 3.5, -4.0, 0.0, 1.75,
    ];

    let actual = qwen_full_attention_prelude_metal_fused(&runtime, &input, &q4, &dense)
        .expect("fused full attention prelude");
    let expected = qwen_full_attention_prelude_reference(&input, &q4, &dense)
        .expect("reference full attention prelude");

    assert_eq!(actual.batch_size, expected.batch_size);
    assert_eq!(actual.num_attention_heads, expected.num_attention_heads);
    assert_eq!(actual.num_key_value_heads, expected.num_key_value_heads);
    assert_eq!(actual.head_dim, expected.head_dim);
    assert_close(&actual.q, &expected.q, 1.0e-5);
    assert_close(&actual.q_gate, &expected.q_gate, 1.0e-5);
    assert_close(&actual.k, &expected.k, 1.0e-5);
    assert_close(&actual.v, &expected.v, 1.0e-5);
}

#[test]
fn qwen_full_attention_output_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_full_attention_q4();
    let attention_output = [
        1.0_f32, -2.0, 0.5, 3.0, //
        -0.25, 0.75, -1.5, 2.5,
    ];
    let q_gate = [
        0.125_f32, -0.375, 1.25, -2.25, //
        3.5, -4.0, 0.0, 1.75,
    ];

    let actual = qwen_full_attention_output_metal_fused(&runtime, &attention_output, &q_gate, &q4)
        .expect("fused full attention output");
    let expected = qwen_full_attention_output_reference(&attention_output, &q_gate, &q4)
        .expect("reference full attention output");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_full_attention_context_reference_applies_rope_and_causal_mask() {
    let prelude = QwenFullAttentionPrelude {
        batch_size: 3,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 2,
        q: vec![
            1.0_f32, 0.5, -0.5, 1.0, //
            0.25, -1.0, 1.5, 0.75, //
            -0.75, 0.5, 0.5, -1.25,
        ],
        q_gate: vec![0.0_f32; 12],
        k: vec![0.5_f32, 1.0, -1.0, 0.25, 0.75, -0.5],
        v: vec![1.0_f32, -2.0, 0.5, 1.5, -1.0, 0.25],
    };

    let actual =
        qwen_full_attention_context_reference(&prelude, 2, 100.0).expect("attention context");

    let q = reference_rope_mlx_nontraditional(
        &prelude.q,
        prelude.batch_size,
        prelude.num_attention_heads,
        prelude.head_dim,
        2,
        100.0,
    );
    let k = reference_rope_mlx_nontraditional(
        &prelude.k,
        prelude.batch_size,
        prelude.num_key_value_heads,
        prelude.head_dim,
        2,
        100.0,
    );
    let expected = reference_causal_attention(
        &q,
        &k,
        &prelude.v,
        prelude.batch_size,
        prelude.num_attention_heads,
        prelude.num_key_value_heads,
        prelude.head_dim,
    );
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_full_attention_context_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let prelude = QwenFullAttentionPrelude {
        batch_size: 3,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 2,
        q: vec![
            1.0_f32, 0.5, -0.5, 1.0, //
            0.25, -1.0, 1.5, 0.75, //
            -0.75, 0.5, 0.5, -1.25,
        ],
        q_gate: vec![0.0_f32; 12],
        k: vec![0.5_f32, 1.0, -1.0, 0.25, 0.75, -0.5],
        v: vec![1.0_f32, -2.0, 0.5, 1.5, -1.0, 0.25],
    };

    let actual = qwen_full_attention_context_metal_fused(&runtime, &prelude, 2, 100.0)
        .expect("fused attention context");
    let expected =
        qwen_full_attention_context_reference(&prelude, 2, 100.0).expect("reference context");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_full_attention_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_full_attention_q4();
    let dense = mini_full_attention_dense();
    let config = mini_full_attention_config();
    let input = [
        1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.5, //
        0.125, -0.375, 1.25, -2.25, 3.5, -4.0, 0.0, 1.75,
    ];

    let actual = qwen_full_attention_metal_fused(&runtime, &input, &q4, &dense, &config)
        .expect("fused full attention");
    let expected =
        qwen_full_attention_reference(&input, &q4, &dense, &config).expect("reference attention");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_full_attention_metal_fused_tensor_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_full_attention_q4();
    let dense = mini_full_attention_dense();
    let config = mini_full_attention_config();
    let input = [
        1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.5, //
        0.125, -0.375, 1.25, -2.25, 3.5, -4.0, 0.0, 1.75,
    ];
    let input_tensor = runtime
        .tensor_from_f32_slice([2, 8], &input)
        .expect("create input tensor");

    let actual =
        qwen_full_attention_metal_fused_tensor(&runtime, &input_tensor, &q4, &dense, &config)
            .expect("fused full attention tensor");
    let expected =
        qwen_full_attention_reference(&input, &q4, &dense, &config).expect("reference attention");

    assert_eq!(actual.shape().dims(), &[2, 8]);
    assert_close(
        &actual.read_f32().expect("read tensor output"),
        &expected,
        1.0e-5,
    );
}

#[test]
fn qwen_full_attention_config_derives_rotary_dim_from_text_config() {
    let text_config = QwenTextConfig {
        hidden_size: 2560,
        intermediate_size: 9216,
        head_dim: 256,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        linear_key_head_dim: 128,
        linear_value_head_dim: 128,
        linear_num_key_heads: 16,
        linear_num_value_heads: 32,
        linear_conv_kernel_dim: 4,
        num_hidden_layers: 32,
        partial_rotary_factor: 0.25,
        rms_norm_eps: 1.0e-6,
        rope_theta: 10_000_000.0,
        vocab_size: 248320,
        layer_types: vec!["full_attention".to_string()],
    };

    let actual =
        QwenFullAttentionConfig::from_text_config(&text_config).expect("derive attention config");

    assert_eq!(actual.head_dim, 256);
    assert_eq!(actual.hidden_size, 2560);
    assert_eq!(actual.num_attention_heads, 16);
    assert_eq!(actual.num_key_value_heads, 4);
    assert_eq!(actual.rotary_dim, 64);
    assert_eq!(actual.rms_norm_epsilon, 1.0e-6);
    assert_eq!(actual.rope_theta, 10_000_000.0);
}

#[test]
fn qwen_linear_attention_config_derives_projection_shapes_from_text_config() {
    let text_config = QwenTextConfig {
        hidden_size: 2560,
        intermediate_size: 9216,
        head_dim: 256,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        linear_key_head_dim: 128,
        linear_value_head_dim: 128,
        linear_num_key_heads: 16,
        linear_num_value_heads: 32,
        linear_conv_kernel_dim: 4,
        num_hidden_layers: 32,
        partial_rotary_factor: 0.25,
        rms_norm_eps: 1.0e-6,
        rope_theta: 10_000_000.0,
        vocab_size: 248320,
        layer_types: vec!["linear_attention".to_string()],
    };

    let actual =
        QwenLinearAttentionConfig::from_text_config(&text_config).expect("derive linear config");

    assert_eq!(actual.hidden_size, 2560);
    assert_eq!(actual.intermediate_size, 9216);
    assert_eq!(actual.num_key_heads, 16);
    assert_eq!(actual.num_value_heads, 32);
    assert_eq!(actual.key_head_dim, 128);
    assert_eq!(actual.value_head_dim, 128);
    assert_eq!(actual.key_value_features, 2048);
    assert_eq!(actual.value_features, 4096);
    assert_eq!(actual.qkv_features, 8192);
    assert_eq!(actual.gate_features, 32);
    assert_eq!(actual.conv_kernel_dim, 4);
    assert_eq!(actual.linear_norm_features, 128);
    assert_eq!(actual.rms_norm_epsilon, 1.0e-6);
}

#[test]
fn qwen_linear_attention_reference_applies_conv_gated_delta_and_output_projection() {
    let q4 = mini_linear_attention_q4();
    let dense = mini_linear_attention_dense();
    let config = mini_linear_attention_config();
    let input = [
        0.5_f32, -1.0, 1.5, 2.0, //
        1.0, 0.25, -0.75, 0.5,
    ];

    let actual = qwen_linear_attention_reference(&input, &q4, &dense, &config)
        .expect("reference linear attention");

    let expected = [
        -0.4064461_f32,
        -0.477358,
        -0.8838041,
        -0.8128922,
        1.0296659,
        0.019783823,
        1.0494498,
        2.0593319,
    ];
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_linear_attention_qkv_conv_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_linear_attention_q4();
    let dense = mini_linear_attention_dense();
    let config = mini_linear_attention_config();
    let input = [
        0.5_f32, -1.0, 1.5, 2.0, //
        1.0, 0.25, -0.75, 0.5,
    ];
    let qkv = q4
        .in_proj_qkv
        .matrix
        .linear_f32_reference(&input, 2, None)
        .expect("reference qkv projection");

    let actual = qwen_linear_attention_qkv_conv_metal_fused(&runtime, &input, &q4, &dense, &config)
        .expect("metal qkv conv");
    let expected = reference_depthwise_causal_conv1d_silu(
        &qkv,
        &dense.conv1d_weight.values,
        2,
        config.qkv_features,
        config.conv_kernel_dim,
    );

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_linear_attention_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_linear_attention_q4();
    let dense = mini_linear_attention_dense();
    let config = mini_linear_attention_config();
    let input = [
        0.5_f32, -1.0, 1.5, 2.0, //
        1.0, 0.25, -0.75, 0.5,
    ];

    let actual = qwen_linear_attention_metal_fused(&runtime, &input, &q4, &dense, &config)
        .expect("metal linear attention");
    let expected = qwen_linear_attention_reference(&input, &q4, &dense, &config)
        .expect("reference linear attention");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_full_attention_residual_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_full_attention_q4();
    let dense = mini_full_attention_dense();
    let config = mini_full_attention_config();
    let input = [
        1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.5, //
        0.125, -0.375, 1.25, -2.25, 3.5, -4.0, 0.0, 1.75,
    ];

    let actual = qwen_full_attention_residual_metal_fused(&runtime, &input, &q4, &dense, &config)
        .expect("fused full attention residual");
    let expected = qwen_full_attention_residual_reference(&input, &q4, &dense, &config)
        .expect("reference full attention residual");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_full_attention_transformer_block_reference_composes_attention_and_mlp_residuals() {
    let q4 = mini_full_attention_q4();
    let dense = mini_full_attention_dense();
    let config = mini_full_attention_config();
    let input = [
        1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.5, //
        0.125, -0.375, 1.25, -2.25, 3.5, -4.0, 0.0, 1.75,
    ];

    let actual = qwen_full_attention_transformer_block_reference(&input, &q4, &dense, &config)
        .expect("reference full attention transformer block");
    let attention_residual = qwen_full_attention_residual_reference(&input, &q4, &dense, &config)
        .expect("reference full attention residual");
    let expected = qwen_post_attention_mlp_residual_reference(
        &attention_residual,
        &dense.post_attention_layernorm_weight,
        &q4.mlp,
        config.rms_norm_epsilon,
    )
    .expect("reference mlp residual");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_full_attention_transformer_block_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_full_attention_q4();
    let dense = mini_full_attention_dense();
    let config = mini_full_attention_config();
    let input = [
        1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.5, //
        0.125, -0.375, 1.25, -2.25, 3.5, -4.0, 0.0, 1.75,
    ];

    let actual =
        qwen_full_attention_transformer_block_metal_fused(&runtime, &input, &q4, &dense, &config)
            .expect("fused full attention transformer block");
    let expected = qwen_full_attention_transformer_block_reference(&input, &q4, &dense, &config)
        .expect("reference full attention transformer block");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_full_attention_decode_context_metal_fused_updates_cache_and_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let config = mini_full_attention_config();
    let mut reference_cache =
        QwenFullAttentionKvCache::new(config.num_key_value_heads, config.head_dim)
            .expect("reference cache");
    let mut metal_cache =
        QwenFullAttentionKvCache::new(config.num_key_value_heads, config.head_dim)
            .expect("metal cache");
    let first = decode_prelude(&[1.0, 0.5, -0.5, 1.0], &[0.5, 1.0], &[1.0, -2.0]);
    let second = decode_prelude(&[0.25, -1.0, 1.5, 0.75], &[-1.0, 0.25], &[0.5, 1.5]);

    let first_reference =
        qwen_full_attention_decode_context_reference(&first, &mut reference_cache, &config)
            .expect("first reference decode");
    let first_actual =
        qwen_full_attention_decode_context_metal_fused(&runtime, &first, &mut metal_cache, &config)
            .expect("first metal decode");
    assert_close(&first_actual, &first_reference, 1.0e-5);
    assert_cache_close(&metal_cache, &reference_cache, 1.0e-5);

    let second_reference =
        qwen_full_attention_decode_context_reference(&second, &mut reference_cache, &config)
            .expect("second reference decode");
    let second_actual = qwen_full_attention_decode_context_metal_fused(
        &runtime,
        &second,
        &mut metal_cache,
        &config,
    )
    .expect("second metal decode");

    assert_close(&second_actual, &second_reference, 1.0e-5);
    assert_eq!(metal_cache.seq_len(), 2);
    assert_cache_close(&metal_cache, &reference_cache, 1.0e-5);
}

#[test]
fn qwen_full_attention_decode_context_metal_cached_updates_device_cache_and_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let config = mini_full_attention_config();
    let mut reference_cache =
        QwenFullAttentionKvCache::new(config.num_key_value_heads, config.head_dim)
            .expect("reference cache");
    let mut metal_cache = QwenFullAttentionMetalKvCache::new(
        &runtime,
        config.num_key_value_heads,
        config.head_dim,
        4,
    )
    .expect("metal cache");
    let first = decode_prelude(&[1.0, 0.5, -0.5, 1.0], &[0.5, 1.0], &[1.0, -2.0]);
    let second = decode_prelude(&[0.25, -1.0, 1.5, 0.75], &[-1.0, 0.25], &[0.5, 1.5]);

    let first_reference =
        qwen_full_attention_decode_context_reference(&first, &mut reference_cache, &config)
            .expect("first reference decode");
    let first_actual = qwen_full_attention_decode_context_metal_cached(
        &runtime,
        &first,
        &mut metal_cache,
        &config,
    )
    .expect("first cached metal decode");

    assert_close(&first_actual, &first_reference, 1.0e-5);
    assert_metal_cache_close(&metal_cache, &reference_cache, 1.0e-5);

    let second_reference =
        qwen_full_attention_decode_context_reference(&second, &mut reference_cache, &config)
            .expect("second reference decode");
    let second_actual = qwen_full_attention_decode_context_metal_cached(
        &runtime,
        &second,
        &mut metal_cache,
        &config,
    )
    .expect("second cached metal decode");

    assert_close(&second_actual, &second_reference, 1.0e-5);
    assert_eq!(metal_cache.seq_len(), 2);
    assert_metal_cache_close(&metal_cache, &reference_cache, 1.0e-5);
}

#[test]
fn qwen_mlp_reference_rejects_input_count_mismatch() {
    let mlp = identity_mlp(8);

    let error = qwen_mlp_reference(&[0.0_f32; 7], &mlp).expect_err("mismatch should fail");

    assert!(
        error.to_string().contains("qwen_mlp_reference input count"),
        "unexpected error: {error}"
    );
}

fn mini_full_attention_q4() -> QwenMlxFullAttentionLayerQ4Weights {
    QwenMlxFullAttentionLayerQ4Weights {
        layer_index: 0,
        q_proj: loaded_q4_from_rows(
            "language_model.model.layers.0.self_attn.q_proj",
            &[
                &[1, 0, 0, 0, 0, 0, 0, 0],
                &[0, 1, 0, 0, 0, 0, 0, 0],
                &[0, 0, 1, 0, 0, 0, 0, 0],
                &[0, 0, 0, 1, 0, 0, 0, 0],
                &[0, 0, 0, 0, 1, 0, 0, 0],
                &[0, 0, 0, 0, 0, 1, 0, 0],
                &[0, 0, 0, 0, 0, 0, 1, 0],
                &[0, 0, 0, 0, 0, 0, 0, 1],
            ],
        ),
        k_proj: loaded_q4_from_rows(
            "language_model.model.layers.0.self_attn.k_proj",
            &[&[1, 0, 0, 0, 0, 0, 0, 0], &[0, 1, 0, 0, 0, 0, 0, 0]],
        ),
        v_proj: loaded_q4_from_rows(
            "language_model.model.layers.0.self_attn.v_proj",
            &[&[0, 0, 1, 0, 0, 0, 0, 0], &[0, 0, 0, 1, 0, 0, 0, 0]],
        ),
        o_proj: loaded_q4_from_rows(
            "language_model.model.layers.0.self_attn.o_proj",
            &[
                &[1, 0, 0, 0],
                &[0, 1, 0, 0],
                &[0, 0, 1, 0],
                &[0, 0, 0, 1],
                &[1, 0, 0, 0],
                &[0, 1, 0, 0],
                &[0, 0, 1, 0],
                &[0, 0, 0, 1],
            ],
        ),
        mlp: identity_mlp(8),
    }
}

fn mini_full_attention_dense() -> QwenMlxFullAttentionLayerDenseWeights {
    QwenMlxFullAttentionLayerDenseWeights {
        layer_index: 0,
        input_layernorm_weight: dense_tensor(
            "language_model.model.layers.0.input_layernorm.weight",
            &[8],
            &[1.0; 8],
        ),
        post_attention_layernorm_weight: dense_tensor(
            "language_model.model.layers.0.post_attention_layernorm.weight",
            &[8],
            &[1.0; 8],
        ),
        q_norm_weight: dense_tensor(
            "language_model.model.layers.0.self_attn.q_norm.weight",
            &[2],
            &[1.0, 0.5],
        ),
        k_norm_weight: dense_tensor(
            "language_model.model.layers.0.self_attn.k_norm.weight",
            &[2],
            &[0.75, 1.25],
        ),
    }
}

fn mini_full_attention_config() -> QwenFullAttentionConfig {
    QwenFullAttentionConfig {
        hidden_size: 8,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 2,
        rotary_dim: 2,
        rope_theta: 100.0,
        rms_norm_epsilon: 1.0e-6,
    }
}

fn mini_linear_attention_q4() -> QwenMlxLinearAttentionLayerQ4Weights {
    QwenMlxLinearAttentionLayerQ4Weights {
        layer_index: 0,
        in_proj_qkv: loaded_q4_from_rows(
            "language_model.model.layers.0.linear_attn.in_proj_qkv",
            &[
                &[1, 0, 0, 0],
                &[0, 1, 0, 0],
                &[0, 0, 1, 0],
                &[0, 0, 0, 1],
                &[1, 0, 1, 0],
                &[0, 1, 0, 1],
            ],
        ),
        in_proj_z: loaded_q4_from_rows(
            "language_model.model.layers.0.linear_attn.in_proj_z",
            &[&[1, 0, 0, 0], &[0, 0, 0, 1]],
        ),
        in_proj_a: loaded_q4_from_rows(
            "language_model.model.layers.0.linear_attn.in_proj_a",
            &[&[0, 0, 0, 0]],
        ),
        in_proj_b: loaded_q4_from_rows(
            "language_model.model.layers.0.linear_attn.in_proj_b",
            &[&[0, 0, 0, 0]],
        ),
        out_proj: loaded_q4_from_rows(
            "language_model.model.layers.0.linear_attn.out_proj",
            &[&[1, 0], &[0, 1], &[1, 1], &[2, 0]],
        ),
        mlp: identity_mlp(4),
    }
}

fn mini_linear_attention_dense() -> QwenMlxLinearAttentionLayerDenseWeights {
    QwenMlxLinearAttentionLayerDenseWeights {
        layer_index: 0,
        input_layernorm_weight: dense_tensor(
            "language_model.model.layers.0.input_layernorm.weight",
            &[4],
            &[1.0; 4],
        ),
        post_attention_layernorm_weight: dense_tensor(
            "language_model.model.layers.0.post_attention_layernorm.weight",
            &[4],
            &[1.0; 4],
        ),
        a_log: dense_tensor_with_dtype(
            "language_model.model.layers.0.linear_attn.A_log",
            SafeTensorDType::F32,
            &[1],
            &[0.0],
        ),
        conv1d_weight: dense_tensor(
            "language_model.model.layers.0.linear_attn.conv1d.weight",
            &[6, 2, 1],
            &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        ),
        dt_bias: dense_tensor(
            "language_model.model.layers.0.linear_attn.dt_bias",
            &[1],
            &[0.0],
        ),
        linear_attn_norm_weight: dense_tensor(
            "language_model.model.layers.0.linear_attn.norm.weight",
            &[2],
            &[1.0, 0.5],
        ),
    }
}

fn mini_linear_attention_config() -> QwenLinearAttentionConfig {
    QwenLinearAttentionConfig::from_text_config(&QwenTextConfig {
        hidden_size: 4,
        intermediate_size: 4,
        head_dim: 2,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        linear_key_head_dim: 2,
        linear_value_head_dim: 2,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_conv_kernel_dim: 2,
        num_hidden_layers: 1,
        partial_rotary_factor: 1.0,
        rms_norm_eps: 1.0e-6,
        rope_theta: 100.0,
        vocab_size: 16,
        layer_types: vec!["linear_attention".to_string()],
    })
    .expect("mini linear attention config")
}

fn decode_prelude(q: &[f32], k: &[f32], v: &[f32]) -> QwenFullAttentionPrelude {
    QwenFullAttentionPrelude {
        batch_size: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 2,
        q: q.to_vec(),
        q_gate: vec![0.0; 4],
        k: k.to_vec(),
        v: v.to_vec(),
    }
}

fn identity_mlp(features: usize) -> QwenMlxMlpQ4Weights {
    QwenMlxMlpQ4Weights {
        gate_proj: loaded_q4("language_model.model.layers.0.mlp.gate_proj", features),
        up_proj: loaded_q4("language_model.model.layers.0.mlp.up_proj", features),
        down_proj: loaded_q4("language_model.model.layers.0.mlp.down_proj", features),
    }
}

fn loaded_q4_from_rows(base_name: &'static str, rows: &[&[u8]]) -> LoadedMlxQ4AffineTensor {
    let out_features = rows.len();
    assert!(out_features > 0);
    let in_features = rows[0].len();
    assert!(in_features > 0);
    let values = rows
        .iter()
        .flat_map(|row| {
            assert_eq!(row.len(), in_features);
            row.iter().copied()
        })
        .collect::<Vec<_>>();
    let matrix = Q4AffineMatrix::from_unpacked(
        [out_features, in_features],
        in_features,
        &values,
        &vec![1.0_f32; out_features],
        &vec![0.0_f32; out_features],
    )
    .expect("q4 matrix from rows");
    loaded_q4_with_matrix(base_name, matrix)
}

fn loaded_q4(base_name: &'static str, features: usize) -> LoadedMlxQ4AffineTensor {
    let mut values = vec![0_u8; features * features];
    for index in 0..features {
        values[index * features + index] = 1;
    }
    let scales = vec![1.0_f32; features];
    let biases = vec![0.0_f32; features];
    let matrix =
        Q4AffineMatrix::from_unpacked([features, features], features, &values, &scales, &biases)
            .expect("identity q4 matrix");
    loaded_q4_with_matrix(base_name, matrix)
}

fn loaded_q4_with_matrix(
    base_name: &'static str,
    matrix: Q4AffineMatrix,
) -> LoadedMlxQ4AffineTensor {
    let out_features = matrix.out_features();
    let in_features = matrix.in_features();
    LoadedMlxQ4AffineTensor {
        metadata: MlxQ4AffineTensorMetadata {
            base_name: base_name.to_string(),
            out_features,
            in_features,
            weight_words_per_row: in_features.div_ceil(8),
            groups_per_row: 1,
            weight_dtype: SafeTensorDType::U32,
            scales_dtype: SafeTensorDType::BF16,
            biases_dtype: SafeTensorDType::BF16,
            weight_data_offsets: [0, 0],
            scales_data_offsets: [0, 0],
            biases_data_offsets: [0, 0],
            nibble_order: MlxQ4NibbleOrder::LeastSignificantFirst,
        },
        matrix,
    }
}

fn dense_tensor(name: &'static str, shape: &[usize], values: &[f32]) -> LoadedMlxDenseTensor {
    dense_tensor_with_dtype(name, SafeTensorDType::BF16, shape, values)
}

fn dense_tensor_with_dtype(
    name: &'static str,
    dtype: SafeTensorDType,
    shape: &[usize],
    values: &[f32],
) -> LoadedMlxDenseTensor {
    LoadedMlxDenseTensor {
        metadata: MlxDenseTensorMetadata {
            name: name.to_string(),
            dtype,
            shape: shape.to_vec(),
            data_offsets: [0, 0],
        },
        values: values.to_vec(),
    }
}

fn reference_rms_norm(input: &[f32], weight: &[f32], hidden: usize, epsilon: f32) -> Vec<f32> {
    input
        .chunks_exact(hidden)
        .flat_map(|row| {
            let mean_square = row.iter().map(|value| value * value).sum::<f32>() / hidden as f32;
            let scale = (mean_square + epsilon).sqrt().recip();
            row.iter()
                .zip(weight.iter())
                .map(move |(value, weight)| value * scale * weight)
        })
        .collect()
}

fn reference_rope_mlx_nontraditional(
    input: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
) -> Vec<f32> {
    let mut output = input.to_vec();
    let half_rotary = rotary_dim / 2;
    for token in 0..seq_len {
        for head in 0..num_heads {
            let base = (token * num_heads + head) * head_dim;
            for pair in 0..half_rotary {
                let inv_freq = theta.powf(-(pair as f32) / half_rotary as f32);
                let angle = token as f32 * inv_freq;
                let cos = angle.cos();
                let sin = angle.sin();
                let x1_index = base + pair;
                let x2_index = base + half_rotary + pair;
                let x1 = input[x1_index];
                let x2 = input[x2_index];
                output[x1_index] = x1 * cos - x2 * sin;
                output[x2_index] = x1 * sin + x2 * cos;
            }
        }
    }
    output
}

fn reference_causal_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0_f32; q.len()];
    let scale = (head_dim as f32).sqrt().recip();
    for query_pos in 0..seq_len {
        for head in 0..num_heads {
            let kv_head = head * num_kv_heads / num_heads;
            let q_base = (query_pos * num_heads + head) * head_dim;
            let mut max_score = f32::NEG_INFINITY;
            for key_pos in 0..=query_pos {
                let k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
                let mut score = 0.0_f32;
                for dim in 0..head_dim {
                    score += q[q_base + dim] * k[k_base + dim];
                }
                max_score = max_score.max(score * scale);
            }
            let mut denominator = 0.0_f32;
            for key_pos in 0..=query_pos {
                let k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
                let mut score = 0.0_f32;
                for dim in 0..head_dim {
                    score += q[q_base + dim] * k[k_base + dim];
                }
                denominator += ((score * scale) - max_score).exp();
            }
            for dim in 0..head_dim {
                let mut weighted_sum = 0.0_f32;
                for key_pos in 0..=query_pos {
                    let k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
                    let v_base = (key_pos * num_kv_heads + kv_head) * head_dim;
                    let mut score = 0.0_f32;
                    for score_dim in 0..head_dim {
                        score += q[q_base + score_dim] * k[k_base + score_dim];
                    }
                    let weight = ((score * scale) - max_score).exp() / denominator;
                    weighted_sum += weight * v[v_base + dim];
                }
                output[q_base + dim] = weighted_sum;
            }
        }
    }
    output
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn reference_depthwise_causal_conv1d_silu(
    input: &[f32],
    weight: &[f32],
    seq_len: usize,
    channels: usize,
    kernel_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0_f32; seq_len * channels];
    for token in 0..seq_len {
        for channel in 0..channels {
            let mut sum = 0.0_f32;
            for kernel_index in 0..kernel_dim {
                let conv_input_index = token + kernel_index;
                if conv_input_index + 1 >= kernel_dim {
                    let source_token = conv_input_index + 1 - kernel_dim;
                    if source_token < seq_len {
                        sum += input[source_token * channels + channel]
                            * weight[channel * kernel_dim + kernel_index];
                    }
                }
            }
            output[token * channels + channel] = silu(sum);
        }
    }
    output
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

fn assert_cache_close(
    actual: &QwenFullAttentionKvCache,
    expected: &QwenFullAttentionKvCache,
    tolerance: f32,
) {
    assert_eq!(actual.seq_len(), expected.seq_len());
    assert_eq!(actual.num_key_value_heads(), expected.num_key_value_heads());
    assert_eq!(actual.head_dim(), expected.head_dim());
    assert_close(actual.k(), expected.k(), tolerance);
    assert_close(actual.v(), expected.v(), tolerance);
}

fn assert_metal_cache_close(
    actual: &QwenFullAttentionMetalKvCache<'_>,
    expected: &QwenFullAttentionKvCache,
    tolerance: f32,
) {
    assert_eq!(actual.seq_len(), expected.seq_len());
    assert_eq!(actual.num_key_value_heads(), expected.num_key_value_heads());
    assert_eq!(actual.head_dim(), expected.head_dim());
    assert_close(
        &actual.read_k_f32().expect("read metal k"),
        expected.k(),
        tolerance,
    );
    assert_close(
        &actual.read_v_f32().expect("read metal v"),
        expected.v(),
        tolerance,
    );
}
