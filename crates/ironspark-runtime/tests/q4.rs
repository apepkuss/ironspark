use ironspark_runtime::quant::Q4AffineMatrix;

#[test]
fn q4_affine_matrix_dequantizes_packed_values() {
    let quantized = [
        0_u8, 1, 2, 3, 4, 5, 6, 7, //
        8, 9, 10, 11, 12, 13, 14, 15,
    ];
    let weight = Q4AffineMatrix::from_unpacked(
        [2, 8],
        4,
        &quantized,
        &[0.5, 1.0, 2.0, 4.0],
        &[-1.0, 0.0, 1.0, -2.0],
    )
    .expect("create q4 matrix");

    assert_eq!(weight.out_features(), 2);
    assert_eq!(weight.in_features(), 8);
    assert_eq!(weight.group_size(), 4);
    assert_eq!(weight.groups_per_row(), 2);
    assert_eq!(
        weight.packed_values(),
        &[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]
    );

    let actual = weight.dequantize_f32().expect("dequantize");
    let expected = [
        -1.0, -0.5, 0.0, 0.5, //
        4.0, 5.0, 6.0, 7.0, //
        17.0, 19.0, 21.0, 23.0, //
        46.0, 50.0, 54.0, 58.0,
    ];
    assert_close(&actual, &expected, 1.0e-6);
}

#[test]
fn q4_affine_matrix_imports_mlx_u32_packed_words() {
    let weight = Q4AffineMatrix::from_mlx_u32_words(
        [2, 8],
        4,
        &[0x7654_3210, 0xfedc_ba98],
        &[0.5, 1.0, 2.0, 4.0],
        &[-1.0, 0.0, 1.0, -2.0],
    )
    .expect("create q4 matrix from MLX words");

    assert_eq!(
        weight.packed_values(),
        &[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]
    );

    let actual = weight.dequantize_f32().expect("dequantize");
    let expected = [
        -1.0, -0.5, 0.0, 0.5, //
        4.0, 5.0, 6.0, 7.0, //
        17.0, 19.0, 21.0, 23.0, //
        46.0, 50.0, 54.0, 58.0,
    ];
    assert_close(&actual, &expected, 1.0e-6);
}

#[test]
fn q4_affine_matrix_linear_f32_reference_matches_dequantized_weight() {
    let input = [
        1.0_f32, -2.0, 0.5, //
        3.0, 0.25, -1.5,
    ];
    let q_values = [
        1_u8, 3, 5, //
        7, 9, 11, //
        13, 15, 0, //
        2, 4, 6,
    ];
    let scales = [0.25_f32, -0.5, 0.75, 1.25];
    let biases = [-1.0_f32, 4.0, -2.0, 0.5];
    let output_bias = [0.25_f32, -0.5, 1.0, 2.0];
    let weight =
        Q4AffineMatrix::from_unpacked([4, 3], 3, &q_values, &scales, &biases).expect("q4 weight");

    let actual = weight
        .linear_f32_reference(&input, 2, Some(&output_bias))
        .expect("linear reference");

    let dequantized = weight.dequantize_f32().expect("dequantize");
    let expected = reference_linear(&input, &dequantized, Some(&output_bias), 2, 3, 4);
    assert_close(&actual, &expected, 1.0e-6);
}

#[test]
fn q4_affine_matrix_linear_f32_reference_rejects_bad_input_count() {
    let weight = Q4AffineMatrix::from_unpacked([4, 3], 3, &[0_u8; 12], &[1.0; 4], &[0.0; 4])
        .expect("q4 weight");

    let error = weight
        .linear_f32_reference(&[0.0_f32; 5], 2, None)
        .expect_err("bad input count should fail");

    assert!(
        error
            .to_string()
            .contains("linear_f32_reference input count"),
        "unexpected error: {error}"
    );
}

#[test]
fn q4_affine_matrix_rejects_metadata_mismatch() {
    let error = Q4AffineMatrix::from_unpacked([2, 8], 4, &[0_u8; 16], &[1.0; 3], &[0.0; 4])
        .expect_err("scale count mismatch should fail");

    assert!(
        error.to_string().contains("scale count"),
        "unexpected error: {error}"
    );
}

#[test]
fn q4_affine_matrix_rejects_mlx_u32_word_count_mismatch() {
    let error = Q4AffineMatrix::from_mlx_u32_words([2, 8], 4, &[0x7654_3210], &[1.0; 4], &[0.0; 4])
        .expect_err("MLX word count mismatch should fail");

    assert!(
        error.to_string().contains("mlx q4 word count"),
        "unexpected error: {error}"
    );
}

fn reference_linear(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    batch: usize,
    in_features: usize,
    out_features: usize,
) -> Vec<f32> {
    let mut output = vec![0.0_f32; batch * out_features];
    for row in 0..batch {
        for out_col in 0..out_features {
            let mut sum = bias.map_or(0.0, |bias| bias[out_col]);
            for in_col in 0..in_features {
                sum += input[row * in_features + in_col] * weight[out_col * in_features + in_col];
            }
            output[row * out_features + out_col] = sum;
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
