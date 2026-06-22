use ironspark_qwen::config::{QwenMlxConfig, QwenMlxQuantization, QwenTextConfig};
use ironspark_qwen::forward::{
    qwen_full_attention_context_metal_fused, qwen_full_attention_context_reference,
    qwen_full_attention_decode_context_metal_cached,
    qwen_full_attention_decode_context_metal_fused, qwen_full_attention_decode_context_reference,
    qwen_full_attention_metal_fused, qwen_full_attention_metal_fused_tensor,
    qwen_full_attention_output_metal_fused, qwen_full_attention_output_reference,
    qwen_full_attention_prelude_metal_fused, qwen_full_attention_prelude_reference,
    qwen_full_attention_reference, qwen_full_attention_residual_metal_fused,
    qwen_full_attention_residual_reference, qwen_full_attention_transformer_block_metal_fused,
    qwen_full_attention_transformer_block_reference, qwen_linear_attention_decode_metal_cached,
    qwen_linear_attention_decode_reference, qwen_linear_attention_metal_fused,
    qwen_linear_attention_qkv_conv_metal_fused, qwen_linear_attention_reference,
    qwen_linear_attention_residual_metal_fused, qwen_linear_attention_residual_reference,
    qwen_linear_attention_transformer_block_decode_metal_cached,
    qwen_linear_attention_transformer_block_decode_reference,
    qwen_linear_attention_transformer_block_metal_fused,
    qwen_linear_attention_transformer_block_reference, qwen_mlp_metal_fused, qwen_mlp_reference,
    qwen_post_attention_mlp_residual_metal_fused, qwen_post_attention_mlp_residual_reference,
    QwenFullAttentionConfig, QwenFullAttentionPrelude, QwenLinearAttentionConfig,
};
use ironspark_qwen::generation::{
    qwen_mlx_decode_logits_metal_fused, qwen_mlx_decode_logits_reference,
    qwen_mlx_embed_tokens_metal_fused, qwen_mlx_embed_tokens_reference,
    qwen_mlx_model_hidden_metal_fused, qwen_mlx_model_hidden_reference,
    qwen_mlx_model_logits_metal_fused, qwen_mlx_model_logits_reference,
    qwen_mlx_prefill_last_logits_metal_fused, qwen_mlx_prefill_logits_metal_fused,
    qwen_mlx_prefill_logits_reference, QwenMlxLinearDecodeCache, QwenMlxLinearMetalDecodeCache,
    QwenMlxMetalSession,
};
use ironspark_qwen::generator::{
    GenerateFinishReason, GenerateOptions, QwenGenerator, SamplingOptions,
};
use ironspark_qwen::kv_cache::{
    QwenFullAttentionKvCache, QwenFullAttentionMetalKvCache, QwenLinearAttentionCache,
    QwenLinearAttentionMetalCache,
};
use ironspark_qwen::loader::{
    LoadedMlxDenseTensor, LoadedMlxQ4AffineTensor, MlxDenseTensorMetadata,
    MlxQ4AffineTensorMetadata, MlxQ4NibbleOrder, QwenMlxFullAttentionLayerDenseWeights,
    QwenMlxFullAttentionLayerQ4Weights, QwenMlxLinearAttentionLayerDenseWeights,
    QwenMlxLinearAttentionLayerQ4Weights, QwenMlxMlpQ4Weights, SafeTensorDType,
};
use ironspark_qwen::model::{
    QwenMlxFullAttentionLayerWeights, QwenMlxLayerWeights, QwenMlxLinearAttentionLayerWeights,
    QwenMlxModelWeights,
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
fn qwen_linear_attention_residual_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_linear_attention_q4();
    let dense = mini_linear_attention_dense();
    let config = mini_linear_attention_config();
    let input = [
        0.5_f32, -1.0, 1.5, 2.0, //
        1.0, 0.25, -0.75, 0.5,
    ];

    let actual = qwen_linear_attention_residual_metal_fused(&runtime, &input, &q4, &dense, &config)
        .expect("metal linear attention residual");
    let expected = qwen_linear_attention_residual_reference(&input, &q4, &dense, &config)
        .expect("reference linear attention residual");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_linear_attention_transformer_block_metal_fused_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_linear_attention_q4();
    let dense = mini_linear_attention_dense();
    let config = mini_linear_attention_config();
    let input = [
        0.5_f32, -1.0, 1.5, 2.0, //
        1.0, 0.25, -0.75, 0.5,
    ];

    let actual =
        qwen_linear_attention_transformer_block_metal_fused(&runtime, &input, &q4, &dense, &config)
            .expect("metal linear attention block");
    let expected = qwen_linear_attention_transformer_block_reference(&input, &q4, &dense, &config)
        .expect("reference linear attention block");

    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen_linear_attention_decode_metal_cached_matches_prefill_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_linear_attention_q4();
    let dense = mini_linear_attention_dense();
    let config = mini_linear_attention_config();
    let input = [
        0.5_f32, -1.0, 1.5, 2.0, //
        1.0, 0.25, -0.75, 0.5,
    ];
    let mut reference_cache = QwenLinearAttentionCache::new(
        config.num_key_heads,
        config.num_value_heads,
        config.key_head_dim,
        config.value_head_dim,
        config.qkv_features,
        config.conv_kernel_dim,
    )
    .expect("reference linear cache");
    let mut metal_cache = QwenLinearAttentionMetalCache::new(
        &runtime,
        config.num_key_heads,
        config.num_value_heads,
        config.key_head_dim,
        config.value_head_dim,
        config.qkv_features,
        config.conv_kernel_dim,
    )
    .expect("metal linear cache");

    let mut reference = Vec::new();
    let mut actual = Vec::new();
    for token in input.chunks_exact(config.hidden_size) {
        reference.extend(
            qwen_linear_attention_decode_reference(
                token,
                &q4,
                &dense,
                &config,
                &mut reference_cache,
            )
            .expect("reference decode"),
        );
        actual.extend(
            qwen_linear_attention_decode_metal_cached(
                &runtime,
                token,
                &q4,
                &dense,
                &config,
                &mut metal_cache,
            )
            .expect("metal decode"),
        );
    }

    let expected_prefill =
        qwen_linear_attention_reference(&input, &q4, &dense, &config).expect("prefill reference");

    assert_eq!(reference_cache.seq_len(), 2);
    assert_eq!(metal_cache.seq_len(), 2);
    assert_close(&reference, &expected_prefill, 1.0e-5);
    assert_close(&actual, &expected_prefill, 1.0e-5);
}

#[test]
fn qwen_linear_attention_transformer_block_decode_metal_cached_matches_prefill_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let q4 = mini_linear_attention_q4();
    let dense = mini_linear_attention_dense();
    let config = mini_linear_attention_config();
    let input = [
        0.5_f32, -1.0, 1.5, 2.0, //
        1.0, 0.25, -0.75, 0.5,
    ];
    let mut reference_cache = QwenLinearAttentionCache::new(
        config.num_key_heads,
        config.num_value_heads,
        config.key_head_dim,
        config.value_head_dim,
        config.qkv_features,
        config.conv_kernel_dim,
    )
    .expect("reference linear cache");
    let mut metal_cache = QwenLinearAttentionMetalCache::new(
        &runtime,
        config.num_key_heads,
        config.num_value_heads,
        config.key_head_dim,
        config.value_head_dim,
        config.qkv_features,
        config.conv_kernel_dim,
    )
    .expect("metal linear cache");

    let mut reference = Vec::new();
    let mut actual = Vec::new();
    for token in input.chunks_exact(config.hidden_size) {
        reference.extend(
            qwen_linear_attention_transformer_block_decode_reference(
                token,
                &q4,
                &dense,
                &config,
                &mut reference_cache,
            )
            .expect("reference block decode"),
        );
        actual.extend(
            qwen_linear_attention_transformer_block_decode_metal_cached(
                &runtime,
                token,
                &q4,
                &dense,
                &config,
                &mut metal_cache,
            )
            .expect("metal block decode"),
        );
    }

    let expected_prefill =
        qwen_linear_attention_transformer_block_reference(&input, &q4, &dense, &config)
            .expect("prefill block reference");

    assert_eq!(reference_cache.seq_len(), 2);
    assert_eq!(metal_cache.seq_len(), 2);
    assert_close(&reference, &expected_prefill, 1.0e-5);
    assert_close(&actual, &expected_prefill, 1.0e-5);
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
fn qwen_mlx_model_logits_metal_fused_matches_reference_for_linear_attention_layer() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_linear_attention_model();
    let input = [
        0.5_f32, -1.0, 1.5, 2.0, //
        1.0, 0.25, -0.75, 0.5,
    ];

    let actual_hidden = qwen_mlx_model_hidden_metal_fused(&runtime, &input, &model)
        .expect("metal model hidden states");
    let expected_hidden =
        qwen_mlx_model_hidden_reference(&input, &model).expect("reference model hidden states");
    assert_close(&actual_hidden, &expected_hidden, 1.0e-5);

    let actual_logits =
        qwen_mlx_model_logits_metal_fused(&runtime, &input, &model).expect("metal model logits");
    let expected_logits =
        qwen_mlx_model_logits_reference(&input, &model).expect("reference model logits");

    assert_eq!(actual_logits.len(), 8);
    assert_close(&actual_logits, &expected_logits, 1.0e-5);
}

#[test]
fn qwen_mlx_prefill_logits_metal_fused_embeds_tokens_and_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_linear_attention_model();
    let token_ids = [3_u32, 1];

    let actual_embeddings = qwen_mlx_embed_tokens_metal_fused(&runtime, &token_ids, &model)
        .expect("metal token embeddings");
    let expected_embeddings =
        qwen_mlx_embed_tokens_reference(&token_ids, &model).expect("reference token embeddings");
    assert_close(&actual_embeddings, &expected_embeddings, 1.0e-6);

    let actual_logits = qwen_mlx_prefill_logits_metal_fused(&runtime, &token_ids, &model)
        .expect("metal prefill logits");
    let expected_logits =
        qwen_mlx_prefill_logits_reference(&token_ids, &model).expect("reference prefill logits");

    assert_eq!(actual_logits.len(), 8);
    assert_close(&actual_logits, &expected_logits, 1.0e-5);
}

#[test]
fn qwen_mlx_decode_logits_metal_fused_matches_prefill_for_linear_attention_model() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_linear_attention_model();
    let token_ids = [3_u32, 1];
    let mut reference_cache =
        QwenMlxLinearDecodeCache::new(&model).expect("reference decode cache");
    let mut metal_cache =
        QwenMlxLinearMetalDecodeCache::new(&runtime, &model).expect("metal decode cache");

    let mut reference = Vec::new();
    let mut actual = Vec::new();
    for token_id in token_ids {
        reference.extend(
            qwen_mlx_decode_logits_reference(token_id, &model, &mut reference_cache)
                .expect("reference decode logits"),
        );
        actual.extend(
            qwen_mlx_decode_logits_metal_fused(&runtime, token_id, &model, &mut metal_cache)
                .expect("metal decode logits"),
        );
    }

    let expected_prefill =
        qwen_mlx_prefill_logits_reference(&token_ids, &model).expect("prefill logits");

    assert_close(&reference, &expected_prefill, 1.0e-5);
    assert_close(&actual, &expected_prefill, 1.0e-5);
}

#[test]
fn qwen_mlx_metal_session_prefill_fills_cache_and_decode_continues_context() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_linear_attention_model();
    let prefix = [3_u32, 1];
    let next_token = 2_u32;
    let mut session = QwenMlxMetalSession::new(&runtime, &model, 8).expect("metal session");
    assert_eq!(session.decoded_len(), 0);

    let actual_prefix = session.prefill_logits(&prefix).expect("session prefill");
    let expected_prefix =
        qwen_mlx_prefill_logits_reference(&prefix, &model).expect("reference prefill");
    assert_close(&actual_prefix, &expected_prefix, 1.0e-5);
    assert_eq!(session.decoded_len(), prefix.len());

    let actual_next = session.decode_logits(next_token).expect("session decode");
    assert_eq!(session.decoded_len(), prefix.len() + 1);
    let mut reference_cache =
        QwenMlxLinearDecodeCache::new(&model).expect("reference decode cache");
    for token_id in prefix {
        qwen_mlx_decode_logits_reference(token_id, &model, &mut reference_cache)
            .expect("advance reference cache");
    }
    let expected_next = qwen_mlx_decode_logits_reference(next_token, &model, &mut reference_cache)
        .expect("reference next token");

    assert_close(&actual_next, &expected_next, 1.0e-5);

    session.reset_decode_cache().expect("reset session cache");
    assert_eq!(session.decoded_len(), 0);
}

#[test]
fn qwen_mlx_metal_session_prefill_fills_full_attention_cache_and_decode_continues_context() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_full_attention_model();
    let token_ids = [3_u32, 1];
    let next_token = 2_u32;
    let mut session = QwenMlxMetalSession::new(&runtime, &model, 8).expect("metal session");

    let actual_prefix = session.prefill_logits(&token_ids).expect("session prefill");
    let expected_prefix =
        qwen_mlx_prefill_logits_reference(&token_ids, &model).expect("reference prefill");
    assert_close(&actual_prefix, &expected_prefix, 1.0e-5);
    assert_eq!(session.decoded_len(), token_ids.len());

    let actual_next = session.decode_logits(next_token).expect("session decode");
    let expected_all = qwen_mlx_prefill_logits_reference(&[3, 1, next_token], &model)
        .expect("reference full sequence prefill");
    assert_close(&actual_next, &expected_all[16..24], 1.0e-5);
    assert_eq!(session.decoded_len(), token_ids.len() + 1);
}

#[test]
fn qwen_mlx_metal_session_supports_mixed_full_and_linear_attention_decode() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1];
    let next_token = 2_u32;
    let mut session = QwenMlxMetalSession::new(&runtime, &model, 8).expect("metal session");

    let actual_prefix = session.prefill_logits(&prefix).expect("session prefill");
    let expected_prefix =
        qwen_mlx_prefill_logits_reference(&prefix, &model).expect("reference prefill");
    assert_close(&actual_prefix, &expected_prefix, 1.0e-5);
    assert_eq!(session.decoded_len(), prefix.len());

    let actual_next = session.decode_logits(next_token).expect("session decode");
    let expected_all = qwen_mlx_prefill_logits_reference(&[3, 1, next_token], &model)
        .expect("reference full sequence prefill");
    assert_close(&actual_next, &expected_all[16..24], 1.0e-5);
    assert_eq!(session.decoded_len(), prefix.len() + 1);
}

#[test]
fn qwen_mlx_metal_session_batched_prefill_hydrates_mixed_attention_cache() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1, 0];
    let next_token = 2_u32;
    let mut session = QwenMlxMetalSession::new(&runtime, &model, 8).expect("metal session");

    let actual_prefix = session
        .prefill_logits_batched(&prefix)
        .expect("batched session prefill");
    let expected_prefix =
        qwen_mlx_prefill_logits_reference(&prefix, &model).expect("reference prefill");
    assert_close(&actual_prefix, &expected_prefix, 1.0e-5);
    assert_eq!(session.decoded_len(), prefix.len());

    let actual_next = session.decode_logits(next_token).expect("session decode");
    let expected_all = qwen_mlx_prefill_logits_reference(&[3, 1, 0, next_token], &model)
        .expect("reference full sequence prefill");
    assert_close(&actual_next, &expected_all[24..32], 1.0e-5);
    assert_eq!(session.decoded_len(), prefix.len() + 1);
}

#[test]
fn qwen_mlx_metal_session_hidden_path_matches_reference_and_hydrates_cache() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1, 0];
    let next_token = 2_u32;
    let mut session = QwenMlxMetalSession::new(&runtime, &model, 8).expect("metal session");

    let actual_prefix = session
        .prefill_hidden_batched(&prefix)
        .expect("batched session hidden prefill");
    let prefix_embeddings =
        qwen_mlx_embed_tokens_reference(&prefix, &model).expect("reference prefix embeddings");
    let expected_prefix = qwen_mlx_model_hidden_reference(&prefix_embeddings, &model)
        .expect("reference prefix hidden");
    assert_close(&actual_prefix, &expected_prefix, 1.0e-5);
    assert_eq!(session.decoded_len(), prefix.len());

    let actual_next = session
        .decode_hidden(next_token)
        .expect("session hidden decode");
    let all_tokens = [3_u32, 1, 0, next_token];
    let all_embeddings =
        qwen_mlx_embed_tokens_reference(&all_tokens, &model).expect("reference all embeddings");
    let expected_all =
        qwen_mlx_model_hidden_reference(&all_embeddings, &model).expect("reference all hidden");
    let hidden_size = model.config.text_config.hidden_size;
    let expected_next = &expected_all[prefix.len() * hidden_size..(prefix.len() + 1) * hidden_size];
    assert_close(&actual_next, expected_next, 1.0e-5);
    assert_eq!(session.decoded_len(), prefix.len() + 1);
}

#[test]
fn qwen_mlx_metal_session_prefill_last_logits_projects_only_last_token_and_hydrates_cache() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1, 0];
    let next_token = 2_u32;
    let mut session = QwenMlxMetalSession::new(&runtime, &model, 8).expect("metal session");

    let actual_prefix = session
        .prefill_last_logits_batched(&prefix)
        .expect("session last logits prefill");
    let expected_prefix =
        qwen_mlx_prefill_logits_reference(&prefix, &model).expect("reference full prefill logits");
    assert_eq!(actual_prefix.len(), model.config.text_config.vocab_size);
    assert_close(&actual_prefix, &expected_prefix[16..24], 1.0e-5);
    assert_eq!(session.decoded_len(), prefix.len());

    let stateless_last = qwen_mlx_prefill_last_logits_metal_fused(&runtime, &prefix, &model)
        .expect("stateless last logits prefill");
    assert_close(&stateless_last, &expected_prefix[16..24], 1.0e-5);

    let actual_next = session.decode_logits(next_token).expect("session decode");
    let expected_all = qwen_mlx_prefill_logits_reference(&[3, 1, 0, next_token], &model)
        .expect("reference full sequence prefill");
    assert_close(&actual_next, &expected_all[24..32], 1.0e-5);
    assert_eq!(session.decoded_len(), prefix.len() + 1);
}

#[test]
fn qwen_generator_greedy_token_ids_match_manual_session_loop() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1, 0];
    let mut manual = QwenMlxMetalSession::new(&runtime, &model, 8).expect("manual session");
    let mut logits = manual
        .prefill_last_logits_batched(&prefix)
        .expect("manual prefill");
    let mut expected = Vec::new();
    for _ in 0..2 {
        let token_id = greedy_token_id(&logits);
        expected.push(token_id);
        logits = manual.decode_logits(token_id).expect("manual decode");
    }

    let mut generator = QwenGenerator::new(&runtime, &model, 8).expect("create generator");
    let output = generator
        .generate_token_ids(&prefix, GenerateOptions::new(2))
        .expect("generate token ids");

    assert_eq!(output.prompt_len(), prefix.len());
    assert_eq!(output.generated_token_ids(), expected.as_slice());
    assert_eq!(output.finish_reason(), GenerateFinishReason::Length);
    assert_eq!(output.decoded_len(), prefix.len() + expected.len());
    assert_eq!(generator.decoded_len(), output.decoded_len());
}

#[test]
fn qwen_generator_stops_after_emitting_eos_token_and_advances_cache() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1, 0];
    let mut manual = QwenMlxMetalSession::new(&runtime, &model, 8).expect("manual session");
    let first_logits = manual
        .prefill_last_logits_batched(&prefix)
        .expect("manual prefill");
    let eos_token_id = greedy_token_id(&first_logits);
    let mut generator = QwenGenerator::new(&runtime, &model, 8).expect("create generator");

    let output = generator
        .generate_token_ids(
            &prefix,
            GenerateOptions::new(4).with_eos_token_id(eos_token_id),
        )
        .expect("generate token ids");

    assert_eq!(output.generated_token_ids(), &[eos_token_id]);
    assert_eq!(
        output.finish_reason(),
        GenerateFinishReason::EosToken {
            token_id: eos_token_id
        }
    );
    assert_eq!(output.decoded_len(), prefix.len() + 1);
    assert_eq!(generator.decoded_len(), prefix.len() + 1);
}

#[test]
fn qwen_generator_rejects_generation_that_would_exceed_max_seq_len_before_prefill() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1, 0];
    let mut generator = QwenGenerator::new(&runtime, &model, 4).expect("create generator");

    let error = generator
        .generate_token_ids(&prefix, GenerateOptions::new(2))
        .expect_err("generation should exceed max_seq_len");

    assert!(
        error.to_string().contains("max_seq_len"),
        "unexpected error: {error}"
    );
    assert_eq!(generator.decoded_len(), 0);
}

#[test]
fn qwen_generator_top_k_one_sampling_matches_greedy_argmax() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1, 0];
    let mut manual = QwenMlxMetalSession::new(&runtime, &model, 8).expect("manual session");
    let mut logits = manual
        .prefill_last_logits_batched(&prefix)
        .expect("manual prefill");
    let mut expected = Vec::new();
    for _ in 0..2 {
        let token_id = greedy_token_id(&logits);
        expected.push(token_id);
        logits = manual.decode_logits(token_id).expect("manual decode");
    }
    let sampling = SamplingOptions::new(11).with_temperature(0.7).with_top_k(1);
    let mut generator = QwenGenerator::new(&runtime, &model, 8).expect("create generator");

    let output = generator
        .generate_token_ids(&prefix, GenerateOptions::new(2).with_sampling(sampling))
        .expect("sample token ids");

    assert_eq!(output.generated_token_ids(), expected.as_slice());
    assert_eq!(output.finish_reason(), GenerateFinishReason::Length);
}

#[test]
fn qwen_generator_sampling_is_reproducible_with_same_seed() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1, 0];
    let sampling = SamplingOptions::new(29)
        .with_temperature(1.3)
        .with_top_k(4)
        .with_top_p(0.9);
    let mut first = QwenGenerator::new(&runtime, &model, 8).expect("create first generator");
    let mut second = QwenGenerator::new(&runtime, &model, 8).expect("create second generator");

    let first_output = first
        .generate_token_ids(&prefix, GenerateOptions::new(3).with_sampling(sampling))
        .expect("sample first token ids");
    let second_output = second
        .generate_token_ids(&prefix, GenerateOptions::new(3).with_sampling(sampling))
        .expect("sample second token ids");

    assert_eq!(
        first_output.generated_token_ids(),
        second_output.generated_token_ids()
    );
    assert_eq!(first_output.decoded_len(), second_output.decoded_len());
}

#[test]
fn qwen_generator_rejects_invalid_sampling_options_before_prefill() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1, 0];
    let sampling = SamplingOptions::new(7).with_temperature(0.0);
    let mut generator = QwenGenerator::new(&runtime, &model, 8).expect("create generator");

    let error = generator
        .generate_token_ids(&prefix, GenerateOptions::new(2).with_sampling(sampling))
        .expect_err("invalid sampling options should fail");

    assert!(
        error.to_string().contains("temperature"),
        "unexpected error: {error}"
    );
    assert_eq!(generator.decoded_len(), 0);
}

#[test]
fn qwen_generator_streams_committed_tokens_in_generation_order() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let model = mini_mixed_attention_model();
    let prefix = [3_u32, 1, 0];
    let mut generator = QwenGenerator::new(&runtime, &model, 8).expect("create generator");
    let mut events = Vec::new();

    let output = generator
        .generate_token_ids_streaming(&prefix, GenerateOptions::new(2), |token| {
            events.push((token.token_id(), token.generated_len(), token.decoded_len()));
            Ok(())
        })
        .expect("stream token ids");

    assert_eq!(
        events.iter().map(|event| event.0).collect::<Vec<_>>(),
        output.generated_token_ids()
    );
    assert_eq!(
        events,
        vec![
            (output.generated_token_ids()[0], 1, prefix.len() + 1),
            (output.generated_token_ids()[1], 2, prefix.len() + 2),
        ]
    );
    assert_eq!(output.decoded_len(), prefix.len() + 2);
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

fn mini_linear_attention_model() -> QwenMlxModelWeights {
    let q4 = mini_linear_attention_q4();
    let dense = mini_linear_attention_dense();
    QwenMlxModelWeights {
        config: mini_qwen_mlx_config(4, 4, vec!["linear_attention".to_string()]),
        embed_tokens: loaded_q4_from_rows(
            "language_model.model.embed_tokens",
            &[&[1, 0, 0, 0], &[0, 1, 0, 0], &[0, 0, 1, 0], &[0, 0, 0, 1]],
        ),
        layers: vec![QwenMlxLayerWeights::LinearAttention(Box::new(
            QwenMlxLinearAttentionLayerWeights { q4, dense },
        ))],
        norm_weight: dense_tensor("language_model.model.norm.weight", &[4], &[1.0; 4]),
    }
}

fn mini_full_attention_model() -> QwenMlxModelWeights {
    let q4 = mini_full_attention_q4();
    let dense = mini_full_attention_dense();
    let quantization = QwenMlxQuantization {
        group_size: 8,
        bits: 4,
        mode: "affine".to_string(),
    };
    QwenMlxModelWeights {
        config: QwenMlxConfig {
            architectures: vec!["Qwen3_5ForConditionalGeneration".to_string()],
            model_type: "qwen3_5".to_string(),
            quantization: quantization.clone(),
            quantization_config: quantization,
            text_config: QwenTextConfig {
                hidden_size: 8,
                intermediate_size: 8,
                head_dim: 2,
                num_attention_heads: 2,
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
                vocab_size: 8,
                layer_types: vec!["full_attention".to_string()],
            },
        },
        embed_tokens: loaded_q4_from_rows(
            "language_model.model.embed_tokens",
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
        layers: vec![QwenMlxLayerWeights::FullAttention(Box::new(
            QwenMlxFullAttentionLayerWeights { q4, dense },
        ))],
        norm_weight: dense_tensor("language_model.model.norm.weight", &[8], &[1.0; 8]),
    }
}

fn mini_mixed_attention_model() -> QwenMlxModelWeights {
    let full_q4 = mini_full_attention_q4();
    let full_dense = mini_full_attention_dense();
    let linear_q4 = mini_linear_attention_q4_hidden8();
    let linear_dense = mini_linear_attention_dense_hidden8();
    let quantization = QwenMlxQuantization {
        group_size: 8,
        bits: 4,
        mode: "affine".to_string(),
    };
    QwenMlxModelWeights {
        config: QwenMlxConfig {
            architectures: vec!["Qwen3_5ForConditionalGeneration".to_string()],
            model_type: "qwen3_5".to_string(),
            quantization: quantization.clone(),
            quantization_config: quantization,
            text_config: QwenTextConfig {
                hidden_size: 8,
                intermediate_size: 8,
                head_dim: 2,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                linear_key_head_dim: 2,
                linear_value_head_dim: 2,
                linear_num_key_heads: 1,
                linear_num_value_heads: 1,
                linear_conv_kernel_dim: 2,
                num_hidden_layers: 2,
                partial_rotary_factor: 1.0,
                rms_norm_eps: 1.0e-6,
                rope_theta: 100.0,
                vocab_size: 8,
                layer_types: vec!["full_attention".to_string(), "linear_attention".to_string()],
            },
        },
        embed_tokens: loaded_q4_from_rows(
            "language_model.model.embed_tokens",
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
        layers: vec![
            QwenMlxLayerWeights::FullAttention(Box::new(QwenMlxFullAttentionLayerWeights {
                q4: full_q4,
                dense: full_dense,
            })),
            QwenMlxLayerWeights::LinearAttention(Box::new(QwenMlxLinearAttentionLayerWeights {
                q4: linear_q4,
                dense: linear_dense,
            })),
        ],
        norm_weight: dense_tensor("language_model.model.norm.weight", &[8], &[1.0; 8]),
    }
}

fn mini_qwen_mlx_config(
    hidden_size: usize,
    vocab_size: usize,
    layer_types: Vec<String>,
) -> QwenMlxConfig {
    let quantization = QwenMlxQuantization {
        group_size: hidden_size,
        bits: 4,
        mode: "affine".to_string(),
    };
    QwenMlxConfig {
        architectures: vec!["Qwen3_5ForConditionalGeneration".to_string()],
        model_type: "qwen3_5".to_string(),
        quantization: quantization.clone(),
        quantization_config: quantization,
        text_config: QwenTextConfig {
            hidden_size,
            intermediate_size: hidden_size,
            head_dim: 2,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            linear_key_head_dim: 2,
            linear_value_head_dim: 2,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_conv_kernel_dim: 2,
            num_hidden_layers: layer_types.len(),
            partial_rotary_factor: 1.0,
            rms_norm_eps: 1.0e-6,
            rope_theta: 100.0,
            vocab_size,
            layer_types,
        },
    }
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

fn mini_linear_attention_q4_hidden8() -> QwenMlxLinearAttentionLayerQ4Weights {
    QwenMlxLinearAttentionLayerQ4Weights {
        layer_index: 1,
        in_proj_qkv: loaded_q4_from_rows(
            "language_model.model.layers.1.linear_attn.in_proj_qkv",
            &[
                &[1, 0, 0, 0, 0, 0, 0, 0],
                &[0, 1, 0, 0, 0, 0, 0, 0],
                &[0, 0, 1, 0, 0, 0, 0, 0],
                &[0, 0, 0, 1, 0, 0, 0, 0],
                &[0, 0, 0, 0, 1, 0, 0, 0],
                &[0, 0, 0, 0, 0, 1, 0, 0],
            ],
        ),
        in_proj_z: loaded_q4_from_rows(
            "language_model.model.layers.1.linear_attn.in_proj_z",
            &[&[0, 0, 0, 0, 0, 0, 1, 0], &[0, 0, 0, 0, 0, 0, 0, 1]],
        ),
        in_proj_a: loaded_q4_from_rows(
            "language_model.model.layers.1.linear_attn.in_proj_a",
            &[&[0, 0, 0, 0, 0, 0, 0, 0]],
        ),
        in_proj_b: loaded_q4_from_rows(
            "language_model.model.layers.1.linear_attn.in_proj_b",
            &[&[0, 0, 0, 0, 0, 0, 0, 0]],
        ),
        out_proj: loaded_q4_from_rows(
            "language_model.model.layers.1.linear_attn.out_proj",
            &[
                &[1, 0],
                &[0, 1],
                &[1, 1],
                &[2, 0],
                &[0, 2],
                &[1, 0],
                &[0, 1],
                &[1, 1],
            ],
        ),
        mlp: identity_mlp(8),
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

fn mini_linear_attention_dense_hidden8() -> QwenMlxLinearAttentionLayerDenseWeights {
    QwenMlxLinearAttentionLayerDenseWeights {
        layer_index: 1,
        input_layernorm_weight: dense_tensor(
            "language_model.model.layers.1.input_layernorm.weight",
            &[8],
            &[1.0; 8],
        ),
        post_attention_layernorm_weight: dense_tensor(
            "language_model.model.layers.1.post_attention_layernorm.weight",
            &[8],
            &[1.0; 8],
        ),
        a_log: dense_tensor_with_dtype(
            "language_model.model.layers.1.linear_attn.A_log",
            SafeTensorDType::F32,
            &[1],
            &[0.0],
        ),
        conv1d_weight: dense_tensor(
            "language_model.model.layers.1.linear_attn.conv1d.weight",
            &[6, 2, 1],
            &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        ),
        dt_bias: dense_tensor(
            "language_model.model.layers.1.linear_attn.dt_bias",
            &[1],
            &[0.0],
        ),
        linear_attn_norm_weight: dense_tensor(
            "language_model.model.layers.1.linear_attn.norm.weight",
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

fn greedy_token_id(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index as u32)
        .expect("logits are not empty")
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
