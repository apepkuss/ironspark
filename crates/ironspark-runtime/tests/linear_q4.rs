#![cfg(feature = "metal")]

use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::dtype::DType;
use ironspark_runtime::quant::Q4AffineMatrix;

#[test]
fn linear_q4_reference_matches_dequantized_linear_with_bias() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input_values = [1.0_f32, -2.0, 0.5, 3.0, 0.25, -1.5];
    let q_values = [
        1_u8, 3, 5, //
        7, 9, 11, //
        13, 15, 0, //
        2, 4, 6,
    ];
    let scales = [0.25_f32, -0.5, 0.75, 1.25];
    let biases = [-1.0_f32, 4.0, -2.0, 0.5];
    let bias_values = [0.25_f32, -0.5, 1.0, 2.0];
    let input = runtime
        .tensor_from_f32_slice([2, 3], &input_values)
        .expect("create input");
    let q_weight =
        Q4AffineMatrix::from_unpacked([4, 3], 3, &q_values, &scales, &biases).expect("q4 weight");
    let bias = runtime
        .tensor_from_f32_slice([4], &bias_values)
        .expect("create bias");

    let output = runtime
        .linear_q4_reference(&input, &q_weight, Some(&bias))
        .expect("run q4 reference linear");

    assert_eq!(output.dtype(), DType::F32);
    assert_eq!(output.shape().dims(), &[2, 4]);
    let actual = output.read_f32().expect("read output");
    let dequantized = q_weight.dequantize_f32().expect("dequantize q4 weight");
    let expected = reference_linear(&input_values, &dequantized, Some(&bias_values), 2, 3, 4);
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn linear_q4_reference_rejects_incompatible_input_features() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input = runtime
        .tensor_from_f32_slice([2, 4], &[0.0_f32; 8])
        .expect("create input");
    let q_weight = Q4AffineMatrix::from_unpacked([4, 3], 3, &[0_u8; 12], &[1.0; 4], &[0.0; 4])
        .expect("q4 weight");

    let error = runtime
        .linear_q4_reference(&input, &q_weight, None)
        .expect_err("incompatible shapes should fail");

    assert!(
        error.to_string().contains("linear_q4 input features"),
        "unexpected error: {error}"
    );
}

#[test]
fn linear_q4_fused_matches_reference_with_uploaded_weight() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input_values = [1.0_f32, -2.0, 0.5, 3.0, 0.25, -1.5];
    let q_values = [
        1_u8, 3, 5, //
        7, 9, 11, //
        13, 15, 0, //
        2, 4, 6,
    ];
    let scales = [0.25_f32, -0.5, 0.75, 1.25];
    let biases = [-1.0_f32, 4.0, -2.0, 0.5];
    let bias_values = [0.25_f32, -0.5, 1.0, 2.0];
    let input = runtime
        .tensor_from_f32_slice([2, 3], &input_values)
        .expect("create input");
    let q_weight =
        Q4AffineMatrix::from_unpacked([4, 3], 3, &q_values, &scales, &biases).expect("q4 weight");
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");
    let bias = runtime
        .tensor_from_f32_slice([4], &bias_values)
        .expect("create bias");

    assert_eq!(metal_q_weight.out_features(), 4);
    assert_eq!(metal_q_weight.in_features(), 3);
    assert_eq!(metal_q_weight.group_size(), 3);
    assert_eq!(metal_q_weight.groups_per_row(), 1);

    let fused = runtime
        .linear_q4_fused(&input, &metal_q_weight, Some(&bias))
        .expect("run fused q4 linear");
    let reference = runtime
        .linear_q4_reference(&input, &q_weight, Some(&bias))
        .expect("run reference q4 linear");

    assert_eq!(fused.dtype(), DType::F32);
    assert_eq!(fused.shape().dims(), &[2, 4]);
    assert_close(
        &fused.read_f32().expect("read fused output"),
        &reference.read_f32().expect("read reference output"),
        1.0e-5,
    );
}

#[test]
fn linear_q4_fused_matches_reference_without_bias() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input_values = [1.0_f32, -2.0, 0.5];
    let q_values = [2_u8, 4, 6, 8, 10, 12];
    let scales = [0.125_f32, -0.25];
    let biases = [1.0_f32, 3.0];
    let input = runtime
        .tensor_from_f32_slice([1, 3], &input_values)
        .expect("create input");
    let q_weight =
        Q4AffineMatrix::from_unpacked([2, 3], 3, &q_values, &scales, &biases).expect("q4 weight");
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");

    let fused = runtime
        .linear_q4_fused(&input, &metal_q_weight, None)
        .expect("run fused q4 linear");
    let reference = runtime
        .linear_q4_reference(&input, &q_weight, None)
        .expect("run reference q4 linear");

    assert_eq!(fused.shape().dims(), &[1, 2]);
    assert_close(
        &fused.read_f32().expect("read fused output"),
        &reference.read_f32().expect("read reference output"),
        1.0e-5,
    );
}

#[test]
fn linear_q4_fused_matches_reference_for_group64_decode_profile() {
    assert_q4_fused_profile_matches_reference(1, 128, 192, 64, 1.0e-4);
}

#[test]
fn linear_q4_fused_matches_reference_for_group64_prefill_profile() {
    assert_q4_fused_profile_matches_reference(4, 128, 192, 64, 1.0e-4);
}

#[test]
fn linear_q4_fused_optimized_matches_reference_for_group64_profile() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let batch_size = 3;
    let in_features = 128;
    let out_features = 197;
    let group_size = 64;
    let input_values = patterned_f32(batch_size * in_features, 0.013);
    let q_values = patterned_q4(out_features * in_features);
    let group_count = out_features * (in_features / group_size);
    let scales = patterned_f32(group_count, 0.0007);
    let biases = patterned_f32(group_count, 0.011);
    let bias_values = patterned_f32(out_features, 0.003);
    let input = runtime
        .tensor_from_f32_slice([batch_size, in_features], &input_values)
        .expect("create input");
    let q_weight = Q4AffineMatrix::from_unpacked(
        [out_features, in_features],
        group_size,
        &q_values,
        &scales,
        &biases,
    )
    .expect("q4 weight");
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");
    let bias = runtime
        .tensor_from_f32_slice([out_features], &bias_values)
        .expect("create bias");

    let optimized = runtime
        .linear_q4_fused_optimized(&input, &metal_q_weight, Some(&bias))
        .expect("run optimized fused q4 linear");
    let reference = runtime
        .linear_q4_reference(&input, &q_weight, Some(&bias))
        .expect("run reference q4 linear");

    assert_eq!(optimized.dtype(), DType::F32);
    assert_eq!(optimized.shape().dims(), &[batch_size, out_features]);
    assert_close(
        &optimized.read_f32().expect("read optimized output"),
        &reference.read_f32().expect("read reference output"),
        1.0e-4,
    );
}

#[test]
fn linear_q4_fused_optimized_matches_reference_for_group64_batch4_profile() {
    assert_q4_fused_optimized_profile_matches_reference(4, 128, 197, 64, 1.0e-4);
}

#[test]
fn linear_q4_fused_optimized_matches_reference_for_qmv_fast_profile() {
    assert_q4_fused_optimized_profile_matches_reference(2, 512, 520, 64, 1.0e-4);
}

#[test]
fn linear_q4_fused_optimized_matches_reference_for_qmv_fast_no_bias_profile() {
    assert_q4_fused_optimized_no_bias_profile_matches_reference(2, 512, 544, 64, 1.0e-4);
}

#[test]
fn linear_q4_fused_residual_matches_linear_add_for_qmv_fast_profile() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let batch_size = 2;
    let in_features = 512;
    let out_features = 544;
    let group_size = 64;
    let input_values = patterned_f32(batch_size * in_features, 0.013);
    let residual_values = patterned_f32(batch_size * out_features, 0.007);
    let q_values = patterned_q4(out_features * in_features);
    let group_count = out_features * (in_features / group_size);
    let scales = patterned_f32(group_count, 0.0007);
    let biases = patterned_f32(group_count, 0.011);
    let input = runtime
        .tensor_from_f32_slice([batch_size, in_features], &input_values)
        .expect("create input");
    let residual = runtime
        .tensor_from_f32_slice([batch_size, out_features], &residual_values)
        .expect("create residual");
    let q_weight = Q4AffineMatrix::from_unpacked(
        [out_features, in_features],
        group_size,
        &q_values,
        &scales,
        &biases,
    )
    .expect("q4 weight");
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");

    let fused = runtime
        .linear_q4_fused_residual(&input, &metal_q_weight, &residual)
        .expect("run fused q4 residual linear");
    let linear = runtime
        .linear_q4_fused_optimized(&input, &metal_q_weight, None)
        .expect("run q4 linear");
    let expected = runtime
        .add_f32(&linear, &residual)
        .expect("run reference residual add");

    assert_eq!(fused.dtype(), DType::F32);
    assert_eq!(fused.shape().dims(), &[batch_size, out_features]);
    assert_close(
        &fused.read_f32().expect("read fused residual output"),
        &expected.read_f32().expect("read expected output"),
        1.0e-4,
    );
}

#[test]
fn linear_q4_fused_optimized_matches_reference_for_qmv_fast_batch4_profile() {
    assert_q4_fused_optimized_profile_matches_reference(4, 512, 520, 64, 1.0e-4);
}

#[test]
fn linear_q4_fused_optimized_matches_reference_for_qmv_fast_batch4_no_bias_profile() {
    assert_q4_fused_optimized_no_bias_profile_matches_reference(4, 512, 544, 64, 1.0e-4);
}

#[test]
fn linear_q4_fused_optimized_matches_reference_for_splitk_profile() {
    assert_q4_fused_optimized_profile_matches_reference(1, 9216, 520, 64, 8.0e-4);
}

#[test]
fn linear_q4_fused_optimized_matches_reference_for_splitk_no_bias_profile() {
    assert_q4_fused_optimized_no_bias_profile_matches_reference(1, 9216, 544, 64, 8.0e-4);
}

#[test]
fn linear_q4_fused_optimized_matches_reference_for_splitk_batch4_profile() {
    assert_q4_fused_optimized_profile_matches_reference(4, 9216, 520, 64, 8.0e-4);
}

#[test]
fn linear_q4_f16_cache_matches_reference_for_prefill_profile() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let batch_size = 9;
    let in_features = 64;
    let out_features = 40;
    let group_size = 64;
    let input_values = patterned_f32(batch_size * in_features, 0.013);
    let q_weight = patterned_q4_matrix(out_features, in_features, group_size, 23);
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");
    let input = runtime
        .tensor_from_f32_slice([batch_size, in_features], &input_values)
        .expect("create input");
    let output = runtime
        .linear_q4_f16_cached(&input, &metal_q_weight, None)
        .expect("run f16 cache q4 linear");

    let expected = q_weight
        .linear_f32_reference(&input_values, batch_size, None)
        .expect("reference q4 linear");
    assert_close(
        &output.read_f32().expect("read f16 cache output"),
        &expected,
        4.0e-2,
    );
}

#[test]
fn linear_q4_f16_cache_residual_matches_reference_for_prefill_profile() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let batch_size = 9;
    let in_features = 64;
    let out_features = 40;
    let group_size = 64;
    let input_values = patterned_f32(batch_size * in_features, 0.011);
    let residual_values = patterned_f32(batch_size * out_features, 0.007);
    let q_weight = patterned_q4_matrix(out_features, in_features, group_size, 29);
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");
    let input = runtime
        .tensor_from_f32_slice([batch_size, in_features], &input_values)
        .expect("create input");
    let residual = runtime
        .tensor_from_f32_slice([batch_size, out_features], &residual_values)
        .expect("create residual");
    let output = runtime
        .linear_q4_f16_cached_residual(&input, &metal_q_weight, &residual)
        .expect("run f16 cache residual q4 linear");

    let mut expected = q_weight
        .linear_f32_reference(&input_values, batch_size, None)
        .expect("reference q4 linear");
    for (value, residual) in expected.iter_mut().zip(residual_values) {
        *value += residual;
    }
    assert_close(
        &output.read_f32().expect("read f16 cache residual output"),
        &expected,
        4.0e-2,
    );
}

#[test]
fn linear_q4_f16_mps_matches_reference_for_prefill_profile() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let batch_size = 9;
    let in_features = 64;
    let out_features = 40;
    let group_size = 64;
    let input_values = patterned_f32(batch_size * in_features, 0.013);
    let q_weight = patterned_q4_matrix(out_features, in_features, group_size, 31);
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");
    let input = runtime
        .tensor_from_f32_slice([batch_size, in_features], &input_values)
        .expect("create input");

    let output = runtime
        .linear_q4_f16_mps(&input, &metal_q_weight)
        .expect("run MPS f16 cache q4 linear");

    let expected = q_weight
        .linear_f32_reference(&input_values, batch_size, None)
        .expect("reference q4 linear");
    assert_close(
        &output.read_f32().expect("read MPS f16 cache output"),
        &expected,
        4.0e-2,
    );
}

#[test]
fn linear_q4_f16_only_upload_supports_mps_and_rejects_q4_kernel() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let batch_size = 9;
    let in_features = 64;
    let out_features = 40;
    let group_size = 64;
    let input_values = patterned_f32(batch_size * in_features, 0.015);
    let q_weight = patterned_q4_matrix(out_features, in_features, group_size, 37);
    let metal_q_weight = runtime
        .upload_q4_affine_f16_only(&q_weight)
        .expect("upload f16-only q4 weight");
    let input = runtime
        .tensor_from_f32_slice([batch_size, in_features], &input_values)
        .expect("create input");

    assert!(!metal_q_weight.has_q4_values());
    assert!(metal_q_weight.has_f16_values());

    let output = runtime
        .linear_q4_f16_mps(&input, &metal_q_weight)
        .expect("run MPS f16-only q4 linear");
    let expected = q_weight
        .linear_f32_reference(&input_values, batch_size, None)
        .expect("reference q4 linear");
    assert_close(
        &output.read_f32().expect("read MPS f16-only output"),
        &expected,
        4.0e-2,
    );

    let error = match runtime.linear_q4_fused(&input, &metal_q_weight, None) {
        Ok(_) => panic!("f16-only weight should not run q4 kernel"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("without packed q4 values"),
        "unexpected error: {error}"
    );
}

#[test]
fn mlp_q4_fused_matches_sequential_q4_path() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let batch_size = 3;
    let hidden_size = 8;
    let intermediate_size = 12;
    let group_size = 4;
    let input_values = patterned_f32(batch_size * hidden_size, 0.017);
    let gate_weight = patterned_q4_matrix(intermediate_size, hidden_size, group_size, 3);
    let up_weight = patterned_q4_matrix(intermediate_size, hidden_size, group_size, 11);
    let down_weight = patterned_q4_matrix(hidden_size, intermediate_size, group_size, 19);
    let gate = runtime.upload_q4_affine(&gate_weight).expect("upload gate");
    let up = runtime.upload_q4_affine(&up_weight).expect("upload up");
    let down = runtime.upload_q4_affine(&down_weight).expect("upload down");
    let input = runtime
        .tensor_from_f32_slice([batch_size, hidden_size], &input_values)
        .expect("create input");

    let fused = runtime
        .mlp_q4_fused(&input, &gate, &up, &down)
        .expect("run fused mlp");
    let gate_out = runtime
        .linear_q4_fused(&input, &gate, None)
        .expect("run gate");
    let up_out = runtime.linear_q4_fused(&input, &up, None).expect("run up");
    let activated = runtime.silu_mul_f32(&gate_out, &up_out).expect("run silu");
    let sequential = runtime
        .linear_q4_fused(&activated, &down, None)
        .expect("run down");

    assert_eq!(fused.shape().dims(), &[batch_size, hidden_size]);
    assert_close(
        &fused.read_f32().expect("read fused"),
        &sequential.read_f32().expect("read sequential"),
        1.0e-4,
    );
}

#[test]
fn mlp_q4_fused_low_memory_matches_standard_fused_path() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let batch_size = 3;
    let hidden_size = 8;
    let intermediate_size = 12;
    let group_size = 4;
    let input_values = patterned_f32(batch_size * hidden_size, 0.019);
    let gate_weight = patterned_q4_matrix(intermediate_size, hidden_size, group_size, 5);
    let up_weight = patterned_q4_matrix(intermediate_size, hidden_size, group_size, 13);
    let down_weight = patterned_q4_matrix(hidden_size, intermediate_size, group_size, 23);
    let gate = runtime.upload_q4_affine(&gate_weight).expect("upload gate");
    let up = runtime.upload_q4_affine(&up_weight).expect("upload up");
    let down = runtime.upload_q4_affine(&down_weight).expect("upload down");
    let input = runtime
        .tensor_from_f32_slice([batch_size, hidden_size], &input_values)
        .expect("create input");

    let standard = runtime
        .mlp_q4_fused(&input, &gate, &up, &down)
        .expect("run standard fused mlp");
    let low_memory = runtime
        .mlp_q4_fused_low_memory(&input, &gate, &up, &down)
        .expect("run low-memory fused mlp");

    assert_eq!(low_memory.shape().dims(), &[batch_size, hidden_size]);
    assert_close(
        &low_memory.read_f32().expect("read low-memory fused"),
        &standard.read_f32().expect("read standard fused"),
        1.0e-4,
    );
}

#[test]
fn linear_q4_fused_batch_matches_individual_q4_paths() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let batch_size = 3;
    let in_features = 8;
    let group_size = 4;
    let input_values = patterned_f32(batch_size * in_features, 0.019);
    let qkv_weight = patterned_q4_matrix(14, in_features, group_size, 5);
    let z_weight = patterned_q4_matrix(10, in_features, group_size, 9);
    let a_weight = patterned_q4_matrix(3, in_features, group_size, 13);
    let b_weight = patterned_q4_matrix(3, in_features, group_size, 17);
    let qkv = runtime.upload_q4_affine(&qkv_weight).expect("upload qkv");
    let z = runtime.upload_q4_affine(&z_weight).expect("upload z");
    let a = runtime.upload_q4_affine(&a_weight).expect("upload a");
    let b = runtime.upload_q4_affine(&b_weight).expect("upload b");
    let input = runtime
        .tensor_from_f32_slice([batch_size, in_features], &input_values)
        .expect("create input");

    let batched = runtime
        .linear_q4_fused_batch(&input, &[&qkv, &z, &a, &b])
        .expect("run batched q4 projections");
    let individual = [&qkv, &z, &a, &b]
        .into_iter()
        .map(|weight| {
            runtime
                .linear_q4_fused(&input, weight, None)
                .expect("run individual projection")
        })
        .collect::<Vec<_>>();

    assert_eq!(batched.len(), individual.len());
    for (actual, expected) in batched.iter().zip(individual.iter()) {
        assert_eq!(actual.shape().dims(), expected.shape().dims());
        assert_close(
            &actual.read_f32().expect("read batched output"),
            &expected.read_f32().expect("read individual output"),
            1.0e-5,
        );
    }
}

#[test]
fn linear_q4_fused_rejects_incompatible_input_features() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input = runtime
        .tensor_from_f32_slice([2, 4], &[0.0_f32; 8])
        .expect("create input");
    let q_weight = Q4AffineMatrix::from_unpacked([4, 3], 3, &[0_u8; 12], &[1.0; 4], &[0.0; 4])
        .expect("q4 weight");
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");

    let error = runtime
        .linear_q4_fused(&input, &metal_q_weight, None)
        .expect_err("incompatible shapes should fail");

    assert!(
        error.to_string().contains("linear_q4 input features"),
        "unexpected error: {error}"
    );
}

fn assert_q4_fused_profile_matches_reference(
    batch_size: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
    tolerance: f32,
) {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input_values = patterned_f32(batch_size * in_features, 0.013);
    let q_values = patterned_q4(out_features * in_features);
    let group_count = out_features * (in_features / group_size);
    let scales = patterned_f32(group_count, 0.0007);
    let biases = patterned_f32(group_count, 0.011);
    let bias_values = patterned_f32(out_features, 0.003);
    let input = runtime
        .tensor_from_f32_slice([batch_size, in_features], &input_values)
        .expect("create input");
    let q_weight = Q4AffineMatrix::from_unpacked(
        [out_features, in_features],
        group_size,
        &q_values,
        &scales,
        &biases,
    )
    .expect("q4 weight");
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");
    let bias = runtime
        .tensor_from_f32_slice([out_features], &bias_values)
        .expect("create bias");

    let fused = runtime
        .linear_q4_fused(&input, &metal_q_weight, Some(&bias))
        .expect("run fused q4 linear");
    let reference = runtime
        .linear_q4_reference(&input, &q_weight, Some(&bias))
        .expect("run reference q4 linear");

    assert_eq!(fused.dtype(), DType::F32);
    assert_eq!(fused.shape().dims(), &[batch_size, out_features]);
    assert_close(
        &fused.read_f32().expect("read fused output"),
        &reference.read_f32().expect("read reference output"),
        tolerance,
    );
}

fn assert_q4_fused_optimized_profile_matches_reference(
    batch_size: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
    tolerance: f32,
) {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input_values = patterned_f32(batch_size * in_features, 0.013);
    let q_values = patterned_q4(out_features * in_features);
    let group_count = out_features * (in_features / group_size);
    let scales = patterned_f32(group_count, 0.0007);
    let biases = patterned_f32(group_count, 0.011);
    let bias_values = patterned_f32(out_features, 0.003);
    let input = runtime
        .tensor_from_f32_slice([batch_size, in_features], &input_values)
        .expect("create input");
    let q_weight = Q4AffineMatrix::from_unpacked(
        [out_features, in_features],
        group_size,
        &q_values,
        &scales,
        &biases,
    )
    .expect("q4 weight");
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");
    let bias = runtime
        .tensor_from_f32_slice([out_features], &bias_values)
        .expect("create bias");

    let fused = runtime
        .linear_q4_fused_optimized(&input, &metal_q_weight, Some(&bias))
        .expect("run optimized fused q4 linear");
    let reference = runtime
        .linear_q4_reference(&input, &q_weight, Some(&bias))
        .expect("run reference q4 linear");

    assert_eq!(fused.dtype(), DType::F32);
    assert_eq!(fused.shape().dims(), &[batch_size, out_features]);
    assert_close(
        &fused.read_f32().expect("read optimized output"),
        &reference.read_f32().expect("read reference output"),
        tolerance,
    );
}

fn assert_q4_fused_optimized_no_bias_profile_matches_reference(
    batch_size: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
    tolerance: f32,
) {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input_values = patterned_f32(batch_size * in_features, 0.013);
    let q_values = patterned_q4(out_features * in_features);
    let group_count = out_features * (in_features / group_size);
    let scales = patterned_f32(group_count, 0.0007);
    let biases = patterned_f32(group_count, 0.011);
    let input = runtime
        .tensor_from_f32_slice([batch_size, in_features], &input_values)
        .expect("create input");
    let q_weight = Q4AffineMatrix::from_unpacked(
        [out_features, in_features],
        group_size,
        &q_values,
        &scales,
        &biases,
    )
    .expect("q4 weight");
    let metal_q_weight = runtime
        .upload_q4_affine(&q_weight)
        .expect("upload q4 weight");

    let fused = runtime
        .linear_q4_fused_optimized(&input, &metal_q_weight, None)
        .expect("run optimized fused q4 linear without dense bias");
    let reference = runtime
        .linear_q4_reference(&input, &q_weight, None)
        .expect("run reference q4 linear without dense bias");

    assert_eq!(fused.dtype(), DType::F32);
    assert_eq!(fused.shape().dims(), &[batch_size, out_features]);
    assert_close(
        &fused.read_f32().expect("read optimized output"),
        &reference.read_f32().expect("read reference output"),
        tolerance,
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

fn patterned_f32(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let centered = (index % 29) as f32 - 14.0;
            centered * scale
        })
        .collect()
}

fn patterned_q4(len: usize) -> Vec<u8> {
    (0..len).map(|index| ((index * 7 + 3) % 16) as u8).collect()
}

fn patterned_q4_matrix(
    out_features: usize,
    in_features: usize,
    group_size: usize,
    seed: usize,
) -> Q4AffineMatrix {
    let q_values = (0..out_features * in_features)
        .map(|index| ((index * 7 + seed) % 16) as u8)
        .collect::<Vec<_>>();
    let group_count = out_features * (in_features / group_size);
    let scales = (0..group_count)
        .map(|index| ((index % 17) as f32 - 8.0) * 0.002)
        .collect::<Vec<_>>();
    let biases = (0..group_count)
        .map(|index| ((index % 23) as f32 - 11.0) * 0.01)
        .collect::<Vec<_>>();
    Q4AffineMatrix::from_unpacked(
        [out_features, in_features],
        group_size,
        &q_values,
        &scales,
        &biases,
    )
    .expect("q4 matrix")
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
