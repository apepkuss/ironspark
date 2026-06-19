use ironspark_qwen::forward::{
    qwen_full_attention_output_metal_fused, qwen_full_attention_output_reference,
    qwen_full_attention_prelude_metal_fused, qwen_full_attention_prelude_reference,
    qwen_mlp_metal_fused, qwen_mlp_reference, qwen_post_attention_mlp_residual_metal_fused,
    qwen_post_attention_mlp_residual_reference,
};
use ironspark_qwen::loader::{
    LoadedMlxDenseTensor, LoadedMlxQ4AffineTensor, MlxDenseTensorMetadata,
    MlxQ4AffineTensorMetadata, MlxQ4NibbleOrder, QwenMlxFullAttentionLayerDenseWeights,
    QwenMlxFullAttentionLayerQ4Weights, QwenMlxMlpQ4Weights, SafeTensorDType,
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
    LoadedMlxDenseTensor {
        metadata: MlxDenseTensorMetadata {
            name: name.to_string(),
            dtype: SafeTensorDType::BF16,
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

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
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
