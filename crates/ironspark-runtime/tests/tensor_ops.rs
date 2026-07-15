#![cfg(feature = "metal")]

use ironspark_runtime::backend::metal::{
    CausalAttentionF32Dispatch, DecodeAttentionF32Dispatch, GatedDeltaF32Dispatch,
    GatedDeltaF32Inputs, GatedDeltaWithStateF32Inputs, MetalRuntime, QkRmsNormRopeF32Dispatch,
    RmsNormF32Input, RopeF32Dispatch,
};
use ironspark_runtime::dtype::DType;
use ironspark_runtime::tensor::Device;
use std::time::{Duration, Instant};

#[test]
fn tensor_records_metadata_and_roundtrips_f32_values() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let values = [1.0_f32, -2.0, 3.5, 4.25, 0.0, -8.0];

    let tensor = runtime
        .tensor_from_f32_slice([2, 3], &values)
        .expect("create f32 tensor");

    assert_eq!(tensor.dtype(), DType::F32);
    assert_eq!(tensor.device(), Device::Metal);
    assert_eq!(tensor.shape().dims(), &[2, 3]);
    assert_eq!(tensor.element_count(), values.len());
    assert_eq!(tensor.byte_len(), values.len() * std::mem::size_of::<f32>());
    assert_eq!(tensor.read_f32().expect("read tensor"), values);
}

#[test]
fn rms_norm_f32_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input_values = [1.0_f32, -2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.5];
    let weight_values = [0.5_f32, 1.0, -1.5, 2.0];
    let epsilon = 1.0e-5_f32;
    let input = runtime
        .tensor_from_f32_slice([2, 4], &input_values)
        .expect("create input");
    let weight = runtime
        .tensor_from_f32_slice([4], &weight_values)
        .expect("create weight");

    let output = runtime
        .rms_norm_f32(&input, &weight, epsilon)
        .expect("run rms norm");

    assert_eq!(output.shape().dims(), &[2, 4]);
    assert_eq!(output.dtype(), DType::F32);
    let actual = output.read_f32().expect("read output");
    let expected = reference_rms_norm(&input_values, &weight_values, 4, epsilon);
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn rms_norm_f32_matches_reference_for_large_non_power_of_two_hidden() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let rows = 3;
    let hidden = 300;
    let input_values = patterned_values(rows * hidden, 0.03125);
    let weight_values = patterned_values(hidden, 0.01);
    let epsilon = 1.0e-5_f32;
    let input = runtime
        .tensor_from_f32_slice([rows, hidden], &input_values)
        .expect("create input");
    let weight = runtime
        .tensor_from_f32_slice([hidden], &weight_values)
        .expect("create weight");

    let output = runtime
        .rms_norm_f32(&input, &weight, epsilon)
        .expect("run rms norm");

    assert_eq!(output.shape().dims(), &[rows, hidden]);
    let actual = output.read_f32().expect("read output");
    let expected = reference_rms_norm(&input_values, &weight_values, hidden, epsilon);
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn rms_norm_f32_batch_matches_individual_rms_norms() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let first_values = patterned_values(3 * 8, 0.021);
    let second_values = patterned_values(2 * 8, 0.037);
    let first_weight_values = patterned_values(8, 0.013);
    let second_weight_values = patterned_values(8, 0.019);
    let first_input = runtime
        .tensor_from_f32_slice([3, 8], &first_values)
        .expect("create first input");
    let second_input = runtime
        .tensor_from_f32_slice([2, 8], &second_values)
        .expect("create second input");
    let first_weight = runtime
        .tensor_from_f32_slice([8], &first_weight_values)
        .expect("create first weight");
    let second_weight = runtime
        .tensor_from_f32_slice([8], &second_weight_values)
        .expect("create second weight");

    let batched = runtime
        .rms_norm_f32_batch(&[
            RmsNormF32Input {
                input: &first_input,
                weight: &first_weight,
                epsilon: 1.0e-5,
            },
            RmsNormF32Input {
                input: &second_input,
                weight: &second_weight,
                epsilon: 1.0e-6,
            },
        ])
        .expect("run batched rms norm");
    let first = runtime
        .rms_norm_f32(&first_input, &first_weight, 1.0e-5)
        .expect("run first rms norm");
    let second = runtime
        .rms_norm_f32(&second_input, &second_weight, 1.0e-6)
        .expect("run second rms norm");

    assert_eq!(batched.len(), 2);
    assert_eq!(batched[0].shape().dims(), first.shape().dims());
    assert_eq!(batched[1].shape().dims(), second.shape().dims());
    assert_close(
        &batched[0].read_f32().expect("read first batched"),
        &first.read_f32().expect("read first individual"),
        1.0e-5,
    );
    assert_close(
        &batched[1].read_f32().expect("read second batched"),
        &second.read_f32().expect("read second individual"),
        1.0e-5,
    );
}

#[test]
fn linear_f32_matches_reference_with_bias() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input_values = [1.0_f32, -2.0, 0.5, 3.0, 0.25, -1.5];
    let weight_values = [
        0.5_f32, 1.0, -2.0, -1.0, 0.25, 0.75, 2.0, -0.5, 1.5, 0.0, 3.0, -1.0,
    ];
    let bias_values = [0.25_f32, -0.5, 1.0, 2.0];
    let input = runtime
        .tensor_from_f32_slice([2, 3], &input_values)
        .expect("create input");
    let weight = runtime
        .tensor_from_f32_slice([4, 3], &weight_values)
        .expect("create weight");
    let bias = runtime
        .tensor_from_f32_slice([4], &bias_values)
        .expect("create bias");

    let output = runtime
        .linear_f32(&input, &weight, Some(&bias))
        .expect("run linear");

    assert_eq!(output.shape().dims(), &[2, 4]);
    assert_eq!(output.dtype(), DType::F32);
    let actual = output.read_f32().expect("read output");
    let expected = reference_linear(&input_values, &weight_values, Some(&bias_values), 2, 3, 4);
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn linear_f32_matches_reference_without_bias() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input_values = [1.0_f32, -2.0, 0.5];
    let weight_values = [0.5_f32, 1.0, -2.0, -1.0, 0.25, 0.75];
    let input = runtime
        .tensor_from_f32_slice([1, 3], &input_values)
        .expect("create input");
    let weight = runtime
        .tensor_from_f32_slice([2, 3], &weight_values)
        .expect("create weight");

    let output = runtime
        .linear_f32(&input, &weight, None)
        .expect("run linear");

    assert_eq!(output.shape().dims(), &[1, 2]);
    let actual = output.read_f32().expect("read output");
    let expected = reference_linear(&input_values, &weight_values, None, 1, 3, 2);
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn silu_mul_f32_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let gate_values = [1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75];
    let up_values = [0.5_f32, 1.5, -2.0, 0.25, 3.0, -4.0];
    let gate = runtime
        .tensor_from_f32_slice([2, 3], &gate_values)
        .expect("create gate");
    let up = runtime
        .tensor_from_f32_slice([2, 3], &up_values)
        .expect("create up");

    let output = runtime.silu_mul_f32(&gate, &up).expect("run silu mul");

    assert_eq!(output.shape().dims(), &[2, 3]);
    assert_eq!(output.dtype(), DType::F32);
    let actual = output.read_f32().expect("read output");
    let expected = gate_values
        .iter()
        .zip(up_values.iter())
        .map(|(gate, up)| silu(*gate) * up)
        .collect::<Vec<_>>();
    assert_close(&actual, &expected, 1.0e-6);
}

#[test]
fn sigmoid_mul_f32_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let gate_values = [1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75];
    let value_values = [0.5_f32, 1.5, -2.0, 0.25, 3.0, -4.0];
    let gate = runtime
        .tensor_from_f32_slice([2, 3], &gate_values)
        .expect("create gate");
    let value = runtime
        .tensor_from_f32_slice([2, 3], &value_values)
        .expect("create value");

    let output = runtime
        .sigmoid_mul_f32(&gate, &value)
        .expect("run sigmoid mul");

    assert_eq!(output.shape().dims(), &[2, 3]);
    assert_eq!(output.dtype(), DType::F32);
    let actual = output.read_f32().expect("read output");
    let expected = gate_values
        .iter()
        .zip(value_values.iter())
        .map(|(gate, value)| sigmoid(*gate) * value)
        .collect::<Vec<_>>();
    assert_close(&actual, &expected, 1.0e-6);
}

#[test]
fn depthwise_causal_conv1d_silu_f32_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 4;
    let channels = 3;
    let kernel_dim = 3;
    let input_values = [
        1.0_f32, -2.0, 0.5, 0.25, 1.5, -1.0, -0.75, 0.0, 2.0, 3.0, -0.5, 1.25,
    ];
    let weight_values = [0.0_f32, 0.5, 1.0, -1.0, 0.25, 0.75, 1.5, -0.5, 0.25];
    let input = runtime
        .tensor_from_f32_slice([seq_len, channels], &input_values)
        .expect("create input");
    let weight = runtime
        .tensor_from_f32_slice([channels, kernel_dim, 1], &weight_values)
        .expect("create weight");

    let output = runtime
        .depthwise_causal_conv1d_silu_f32(&input, &weight)
        .expect("run depthwise causal conv1d silu");

    assert_eq!(output.shape().dims(), &[seq_len, channels]);
    assert_eq!(output.dtype(), DType::F32);
    let actual = output.read_f32().expect("read output");
    let expected = reference_depthwise_causal_conv1d_silu(
        &input_values,
        &weight_values,
        seq_len,
        channels,
        kernel_dim,
    );
    assert_close(&actual, &expected, 1.0e-6);
}

#[test]
fn split_q_gate_f32_splits_interleaved_head_blocks() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let values = [
        1.0_f32, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0, //
        5.0, 6.0, 50.0, 60.0, 7.0, 8.0, 70.0, 80.0,
    ];
    let input = runtime
        .tensor_from_f32_slice([2, 8], &values)
        .expect("create q gate");

    let (q, gate) = runtime
        .split_q_gate_f32(&input, 2, 2)
        .expect("split q gate");

    assert_eq!(q.shape().dims(), &[4, 2]);
    assert_eq!(gate.shape().dims(), &[4, 2]);
    assert_eq!(
        q.read_f32().expect("read q"),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    );
    assert_eq!(
        gate.read_f32().expect("read gate"),
        &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    );
}

#[test]
fn split_qkv_f32_splits_linear_attention_blocks() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 2;
    let num_key_heads = 1;
    let num_value_heads = 2;
    let key_head_dim = 2;
    let value_head_dim = 2;
    let values = [
        1.0_f32, 2.0, 10.0, 20.0, 100.0, 200.0, 300.0, 400.0, //
        3.0, 4.0, 30.0, 40.0, 500.0, 600.0, 700.0, 800.0,
    ];
    let input = runtime
        .tensor_from_f32_slice([seq_len, 8], &values)
        .expect("create qkv");

    let (q, k, v) = runtime
        .split_qkv_f32(
            &input,
            num_key_heads,
            num_value_heads,
            key_head_dim,
            value_head_dim,
        )
        .expect("split qkv");

    assert_eq!(q.shape().dims(), &[seq_len * num_key_heads, key_head_dim]);
    assert_eq!(k.shape().dims(), &[seq_len * num_key_heads, key_head_dim]);
    assert_eq!(
        v.shape().dims(),
        &[seq_len * num_value_heads, value_head_dim]
    );
    assert_eq!(q.read_f32().expect("read q"), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(k.read_f32().expect("read k"), &[10.0, 20.0, 30.0, 40.0]);
    assert_eq!(
        v.read_f32().expect("read v"),
        &[100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0]
    );
}

#[test]
fn gated_delta_f32_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 3;
    let num_key_heads = 1;
    let num_value_heads = 2;
    let key_head_dim = 2;
    let value_head_dim = 2;
    let q_values = [0.5_f32, -0.25, 1.0, 0.75, -0.5, 0.25];
    let k_values = [0.25_f32, 0.5, -0.75, 0.125, 0.5, -0.25];
    let v_values = [
        1.0_f32, -0.5, 0.25, 1.5, //
        -1.0, 0.75, 0.5, -0.25, //
        0.125, 0.875, -0.625, 0.375,
    ];
    let a_values = [0.1_f32, -0.2, 0.3, 0.0, -0.4, 0.2];
    let b_values = [-0.25_f32, 0.5, 0.75, -0.125, 0.0, -0.5];
    let a_log_values = [0.0_f32, -0.5];
    let dt_bias_values = [0.125_f32, -0.25];
    let q = runtime
        .tensor_from_f32_slice([seq_len * num_key_heads, key_head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([seq_len * num_key_heads, key_head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([seq_len * num_value_heads, value_head_dim], &v_values)
        .expect("create v");
    let a = runtime
        .tensor_from_f32_slice([seq_len, num_value_heads], &a_values)
        .expect("create a");
    let b = runtime
        .tensor_from_f32_slice([seq_len, num_value_heads], &b_values)
        .expect("create b");
    let a_log = runtime
        .tensor_from_f32_slice([num_value_heads], &a_log_values)
        .expect("create a_log");
    let dt_bias = runtime
        .tensor_from_f32_slice([num_value_heads], &dt_bias_values)
        .expect("create dt_bias");

    let output = runtime
        .gated_delta_f32(
            GatedDeltaF32Inputs {
                q: &q,
                k: &k,
                v: &v,
                a: &a,
                b: &b,
                a_log: &a_log,
                dt_bias: &dt_bias,
            },
            GatedDeltaF32Dispatch {
                seq_len,
                num_key_heads,
                num_value_heads,
                key_head_dim,
                value_head_dim,
            },
        )
        .expect("run gated delta");

    assert_eq!(
        output.shape().dims(),
        &[seq_len * num_value_heads, value_head_dim]
    );
    let actual = output.read_f32().expect("read gated delta output");
    let expected = reference_gated_delta(
        &q_values,
        &k_values,
        &v_values,
        &a_values,
        &b_values,
        &a_log_values,
        &dt_bias_values,
        GatedDeltaF32Dispatch {
            seq_len,
            num_key_heads,
            num_value_heads,
            key_head_dim,
            value_head_dim,
        },
    );
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn gated_delta_f32_with_state_writes_final_recurrent_state() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 3;
    let num_key_heads = 1;
    let num_value_heads = 2;
    let key_head_dim = 2;
    let value_head_dim = 2;
    let q_values = [0.5_f32, -0.25, 1.0, 0.75, -0.5, 0.25];
    let k_values = [0.25_f32, 0.5, -0.75, 0.125, 0.5, -0.25];
    let v_values = [
        1.0_f32, -0.5, 0.25, 1.5, //
        -1.0, 0.75, 0.5, -0.25, //
        0.125, 0.875, -0.625, 0.375,
    ];
    let a_values = [0.1_f32, -0.2, 0.3, 0.0, -0.4, 0.2];
    let b_values = [-0.25_f32, 0.5, 0.75, -0.125, 0.0, -0.5];
    let a_log_values = [0.0_f32, -0.5];
    let dt_bias_values = [0.125_f32, -0.25];
    let q = runtime
        .tensor_from_f32_slice([seq_len * num_key_heads, key_head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([seq_len * num_key_heads, key_head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([seq_len * num_value_heads, value_head_dim], &v_values)
        .expect("create v");
    let a = runtime
        .tensor_from_f32_slice([seq_len, num_value_heads], &a_values)
        .expect("create a");
    let b = runtime
        .tensor_from_f32_slice([seq_len, num_value_heads], &b_values)
        .expect("create b");
    let a_log = runtime
        .tensor_from_f32_slice([num_value_heads], &a_log_values)
        .expect("create a_log");
    let dt_bias = runtime
        .tensor_from_f32_slice([num_value_heads], &dt_bias_values)
        .expect("create dt_bias");
    let state = runtime
        .zeros_f32([num_value_heads * value_head_dim, key_head_dim])
        .expect("create state");

    let output = runtime
        .gated_delta_f32_with_state(
            GatedDeltaWithStateF32Inputs {
                q: &q,
                k: &k,
                v: &v,
                a: &a,
                b: &b,
                a_log: &a_log,
                dt_bias: &dt_bias,
                state: &state,
            },
            GatedDeltaF32Dispatch {
                seq_len,
                num_key_heads,
                num_value_heads,
                key_head_dim,
                value_head_dim,
            },
        )
        .expect("run gated delta with state");

    let dispatch = GatedDeltaF32Dispatch {
        seq_len,
        num_key_heads,
        num_value_heads,
        key_head_dim,
        value_head_dim,
    };
    let actual_output = output.read_f32().expect("read gated delta output");
    let actual_state = state.read_f32().expect("read gated delta state");
    let expected_output = reference_gated_delta(
        &q_values,
        &k_values,
        &v_values,
        &a_values,
        &b_values,
        &a_log_values,
        &dt_bias_values,
        dispatch,
    );
    let expected_state = reference_gated_delta_final_state(
        &k_values,
        &v_values,
        &a_values,
        &b_values,
        &a_log_values,
        &dt_bias_values,
        dispatch,
    );

    assert_eq!(
        output.shape().dims(),
        &[seq_len * num_value_heads, value_head_dim]
    );
    assert_close(&actual_output, &expected_output, 1.0e-5);
    assert_close(&actual_state, &expected_state, 1.0e-5);
}

#[test]
fn rope_f32_matches_mlx_nontraditional_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 2;
    let num_heads = 2;
    let head_dim = 6;
    let rotary_dim = 4;
    let theta = 100.0_f32;
    let values = [
        1.0_f32, 2.0, 3.0, 4.0, 50.0, 60.0, //
        -1.0, -2.0, -3.0, -4.0, 70.0, 80.0, //
        0.5, -1.5, 2.5, -3.5, 90.0, 100.0, //
        -0.25, 0.75, -1.25, 1.75, 110.0, 120.0,
    ];
    let input = runtime
        .tensor_from_f32_slice([seq_len * num_heads, head_dim], &values)
        .expect("create rope input");

    let output = runtime
        .rope_f32(&input, seq_len, num_heads, head_dim, rotary_dim, theta)
        .expect("run rope");

    assert_eq!(output.shape().dims(), &[seq_len * num_heads, head_dim]);
    let actual = output.read_f32().expect("read rope output");
    let expected =
        reference_rope_mlx_nontraditional(&values, seq_len, num_heads, head_dim, rotary_dim, theta);
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn rope_f32_with_position_offset_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 1;
    let num_heads = 2;
    let head_dim = 4;
    let rotary_dim = 4;
    let theta = 100.0_f32;
    let position_offset = 3;
    let values = [
        1.0_f32, 2.0, 3.0, 4.0, //
        -1.0, -2.0, -3.0, -4.0,
    ];
    let input = runtime
        .tensor_from_f32_slice([seq_len * num_heads, head_dim], &values)
        .expect("create rope input");

    let output = runtime
        .rope_f32_with_position_offset(
            &input,
            RopeF32Dispatch {
                seq_len,
                num_heads,
                head_dim,
                rotary_dim,
                theta,
            },
            position_offset,
        )
        .expect("run rope with offset");

    let actual = output.read_f32().expect("read rope output");
    let expected = reference_rope_mlx_nontraditional_with_offset(
        &values,
        seq_len,
        num_heads,
        head_dim,
        rotary_dim,
        theta,
        position_offset,
    );
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qk_rms_norm_rope_f32_matches_separate_norm_and_rope() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 3;
    let num_attention_heads = 4;
    let num_key_value_heads = 2;
    let head_dim = 8;
    let rotary_dim = 6;
    let theta = 1000.0_f32;
    let epsilon = 1.0e-6_f32;
    let q_values = patterned_values(seq_len * num_attention_heads * head_dim, 0.013);
    let k_values = patterned_values(seq_len * num_key_value_heads * head_dim, -0.017);
    let q_weight_values = patterned_values(head_dim, 0.031);
    let k_weight_values = patterned_values(head_dim, -0.019);
    let q_input = runtime
        .tensor_from_f32_slice([seq_len * num_attention_heads, head_dim], &q_values)
        .expect("create q input");
    let k_input = runtime
        .tensor_from_f32_slice([seq_len * num_key_value_heads, head_dim], &k_values)
        .expect("create k input");
    let q_weight = runtime
        .tensor_from_f32_slice([head_dim], &q_weight_values)
        .expect("create q norm weight");
    let k_weight = runtime
        .tensor_from_f32_slice([head_dim], &k_weight_values)
        .expect("create k norm weight");

    let (q_fused, k_fused) = runtime
        .qk_rms_norm_rope_f32(
            &q_input,
            &k_input,
            &q_weight,
            &k_weight,
            QkRmsNormRopeF32Dispatch {
                seq_len,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                rotary_dim,
                theta,
                epsilon,
            },
        )
        .expect("run fused qk norm rope");
    let q_norm = runtime
        .rms_norm_f32(&q_input, &q_weight, epsilon)
        .expect("run q norm");
    let k_norm = runtime
        .rms_norm_f32(&k_input, &k_weight, epsilon)
        .expect("run k norm");
    let q_expected = runtime
        .rope_f32(
            &q_norm,
            seq_len,
            num_attention_heads,
            head_dim,
            rotary_dim,
            theta,
        )
        .expect("run q rope");
    let k_expected = runtime
        .rope_f32(
            &k_norm,
            seq_len,
            num_key_value_heads,
            head_dim,
            rotary_dim,
            theta,
        )
        .expect("run k rope");

    assert_eq!(
        q_fused.shape().dims(),
        &[seq_len * num_attention_heads, head_dim]
    );
    assert_eq!(
        k_fused.shape().dims(),
        &[seq_len * num_key_value_heads, head_dim]
    );
    assert_close(
        &q_fused.read_f32().expect("read fused q"),
        &q_expected.read_f32().expect("read expected q"),
        1.0e-5,
    );
    assert_close(
        &k_fused.read_f32().expect("read fused k"),
        &k_expected.read_f32().expect("read expected k"),
        1.0e-5,
    );
}

#[test]
fn qk_rms_norm_rope_f32_f16_writes_same_f32_outputs() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 4;
    let num_attention_heads = 4;
    let num_key_value_heads = 2;
    let head_dim = 64;
    let rotary_dim = 32;
    let q_values = patterned_values(seq_len * num_attention_heads * head_dim, 0.011);
    let k_values = patterned_values(seq_len * num_key_value_heads * head_dim, 0.013);
    let q_weight_values = patterned_values(head_dim, 0.017);
    let k_weight_values = patterned_values(head_dim, 0.019);
    let q_input = runtime
        .tensor_from_f32_slice([seq_len * num_attention_heads, head_dim], &q_values)
        .expect("create q input");
    let k_input = runtime
        .tensor_from_f32_slice([seq_len * num_key_value_heads, head_dim], &k_values)
        .expect("create k input");
    let q_weight = runtime
        .tensor_from_f32_slice([head_dim], &q_weight_values)
        .expect("create q weight");
    let k_weight = runtime
        .tensor_from_f32_slice([head_dim], &k_weight_values)
        .expect("create k weight");
    let dispatch = QkRmsNormRopeF32Dispatch {
        seq_len,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim,
        theta: 10_000.0,
        epsilon: 1.0e-6,
    };
    let (expected_q, expected_k) = runtime
        .qk_rms_norm_rope_f32(&q_input, &k_input, &q_weight, &k_weight, dispatch)
        .expect("run f32 qk rms rope");

    let (q_output, k_output) = runtime
        .qk_rms_norm_rope_f32_f16(&q_input, &k_input, &q_weight, &k_weight, dispatch)
        .expect("run qk rms rope f32 f16");

    assert_close(
        &q_output.read_f32().expect("read fused q"),
        &expected_q.read_f32().expect("read expected q"),
        1.0e-5,
    );
    assert_close(
        &k_output.read_f32().expect("read fused k"),
        &expected_k.read_f32().expect("read expected k"),
        1.0e-5,
    );
}

#[test]
fn causal_attention_f32_matches_reference_with_grouped_kv_heads() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 3;
    let num_heads = 2;
    let num_kv_heads = 1;
    let head_dim = 2;
    let q_values = [
        1.0_f32, 0.5, -0.5, 1.0, //
        0.25, -1.0, 1.5, 0.75, //
        -0.75, 0.5, 0.5, -1.25,
    ];
    let k_values = [0.5_f32, 1.0, -1.0, 0.25, 0.75, -0.5];
    let v_values = [1.0_f32, -2.0, 0.5, 1.5, -1.0, 0.25];
    let q = runtime
        .tensor_from_f32_slice([seq_len * num_heads, head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &v_values)
        .expect("create v");

    let output = runtime
        .causal_attention_f32(
            &q,
            &k,
            &v,
            CausalAttentionF32Dispatch {
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
            },
        )
        .expect("run causal attention");

    assert_eq!(output.shape().dims(), &[seq_len * num_heads, head_dim]);
    let actual = output.read_f32().expect("read attention output");
    let expected = reference_causal_attention(
        &q_values,
        &k_values,
        &v_values,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
    );
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn causal_attention_f32_matches_reference_for_larger_prefill() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 64;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 8;
    let q_values = patterned_values(seq_len * num_heads * head_dim, 0.01875);
    let k_values = patterned_values(seq_len * num_kv_heads * head_dim, 0.0125);
    let v_values = patterned_values(seq_len * num_kv_heads * head_dim, 0.0175);
    let q = runtime
        .tensor_from_f32_slice([seq_len * num_heads, head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &v_values)
        .expect("create v");

    let output = runtime
        .causal_attention_f32(
            &q,
            &k,
            &v,
            CausalAttentionF32Dispatch {
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
            },
        )
        .expect("run causal attention");

    let actual = output.read_f32().expect("read attention output");
    let expected = reference_causal_attention(
        &q_values,
        &k_values,
        &v_values,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
    );
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn causal_attention_f16_from_f32_tracks_f32_attention() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 8;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 64;
    let q_values = patterned_values(seq_len * num_heads * head_dim, 0.00390625);
    let k_values = patterned_values(seq_len * num_kv_heads * head_dim, 0.004);
    let v_values = patterned_values(seq_len * num_kv_heads * head_dim, 0.0045);
    let q = runtime
        .tensor_from_f32_slice([seq_len * num_heads, head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &v_values)
        .expect("create v");
    let dispatch = CausalAttentionF32Dispatch {
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
    };

    let f32_output = runtime
        .causal_attention_f32(&q, &k, &v, dispatch)
        .expect("run f32 causal attention")
        .read_f32()
        .expect("read f32 output");
    let f16_output = runtime
        .causal_attention_f16_from_f32(&q, &k, &v, dispatch)
        .expect("run f16 causal attention")
        .read_f32()
        .expect("read f16 output");

    assert_close(&f16_output, &f32_output, 2.0e-3);
}

#[test]
fn causal_attention_f16_native_from_f32_tracks_mpsgraph_gqa_attention() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 32;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 64;
    let q_values = patterned_values(seq_len * num_heads * head_dim, 0.00390625);
    let k_values = patterned_values(seq_len * num_kv_heads * head_dim, 0.004);
    let v_values = patterned_values(seq_len * num_kv_heads * head_dim, 0.0045);
    let q = runtime
        .tensor_from_f32_slice([seq_len * num_heads, head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &v_values)
        .expect("create v");
    let dispatch = CausalAttentionF32Dispatch {
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
    };

    let expected = runtime
        .causal_attention_f16_from_f32(&q, &k, &v, dispatch)
        .expect("run mpsgraph f16 causal attention")
        .read_f32()
        .expect("read mpsgraph output");
    let actual = runtime
        .causal_attention_f16_native_from_f32(&q, &k, &v, dispatch)
        .expect("run native f16 causal attention")
        .read_f32()
        .expect("read native output");

    assert_close(&actual, &expected, 2.0e-3);
}

#[test]
fn causal_attention_f16_flash_from_f32_tracks_mpsgraph_qwen_shape() {
    assert_flash_attention_tracks_mpsgraph(35);
}

#[test]
fn causal_attention_f16_flash_from_f32_tracks_mpsgraph_aligned_long_tile() {
    assert_flash_attention_tracks_mpsgraph(512);
}

fn assert_flash_attention_tracks_mpsgraph(seq_len: usize) {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let num_heads = 16;
    let num_kv_heads = 4;
    let head_dim = 256;
    let q_values = patterned_values(seq_len * num_heads * head_dim, 0.00390625);
    let k_values = patterned_values(seq_len * num_kv_heads * head_dim, 0.004);
    let v_values = patterned_values(seq_len * num_kv_heads * head_dim, 0.0045);
    let q = runtime
        .tensor_from_f32_slice([seq_len * num_heads, head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &v_values)
        .expect("create v");
    let dispatch = CausalAttentionF32Dispatch {
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
    };

    let expected = runtime
        .causal_attention_f16_from_f32(&q, &k, &v, dispatch)
        .expect("run mpsgraph f16 causal attention")
        .read_f32()
        .expect("read mpsgraph output");
    let actual = runtime
        .causal_attention_f16_flash_from_f32(&q, &k, &v, dispatch)
        .expect("run flash f16 causal attention")
        .read_f32()
        .expect("read flash output");

    assert_close(&actual, &expected, 3.0e-3);
}

#[test]
fn causal_attention_f16_flash_from_f32_rejects_non_qwen_head_dim() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 2;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 64;
    let q = runtime
        .zeros_f32([seq_len * num_heads, head_dim])
        .expect("create q");
    let k = runtime
        .zeros_f32([seq_len * num_kv_heads, head_dim])
        .expect("create k");
    let v = runtime
        .zeros_f32([seq_len * num_kv_heads, head_dim])
        .expect("create v");

    let error = runtime
        .causal_attention_f16_flash_from_f32(
            &q,
            &k,
            &v,
            CausalAttentionF32Dispatch {
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
            },
        )
        .err()
        .expect("reject unsupported head dimension");

    assert!(
        error
            .to_string()
            .contains("causal_attention flash requires head_dim 256"),
        "unexpected error: {error}"
    );
}

#[test]
fn causal_attention_f16_flash_from_f32_rejects_non_qwen_gqa_factor() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 2;
    let num_heads = 8;
    let num_kv_heads = 4;
    let head_dim = 256;
    let q = runtime
        .zeros_f32([seq_len * num_heads, head_dim])
        .expect("create q");
    let k = runtime
        .zeros_f32([seq_len * num_kv_heads, head_dim])
        .expect("create k");
    let v = runtime
        .zeros_f32([seq_len * num_kv_heads, head_dim])
        .expect("create v");

    let error = runtime
        .causal_attention_f16_flash_from_f32(
            &q,
            &k,
            &v,
            CausalAttentionF32Dispatch {
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
            },
        )
        .err()
        .expect("reject unsupported GQA factor");

    assert!(
        error
            .to_string()
            .contains("causal_attention flash requires GQA factor 4"),
        "unexpected error: {error}"
    );
}

#[test]
fn causal_attention_f16_from_f32_accepts_seq_len_above_4096() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 4097;
    let num_heads = 1;
    let num_kv_heads = 1;
    let head_dim = 16;
    let q_values = patterned_values(seq_len * num_heads * head_dim, 0.001);
    let k_values = patterned_values(seq_len * num_kv_heads * head_dim, 0.0011);
    let v_values = patterned_values(seq_len * num_kv_heads * head_dim, 0.0012);
    let q = runtime
        .tensor_from_f32_slice([seq_len * num_heads, head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([seq_len * num_kv_heads, head_dim], &v_values)
        .expect("create v");

    let output = runtime
        .causal_attention_f16_from_f32(
            &q,
            &k,
            &v,
            CausalAttentionF32Dispatch {
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
            },
        )
        .expect("run long f16 causal attention")
        .read_f32()
        .expect("read output");

    assert_eq!(output.len(), seq_len * num_heads * head_dim);
    assert!(output.iter().all(|value| value.is_finite()));
}

#[test]
fn decode_attention_f32_matches_reference_with_grouped_kv_heads() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let kv_len = 3;
    let num_heads = 2;
    let num_kv_heads = 1;
    let head_dim = 2;
    let q_values = [0.25_f32, -1.0, 1.5, 0.75];
    let k_values = [0.5_f32, 1.0, -1.0, 0.25, 0.75, -0.5];
    let v_values = [1.0_f32, -2.0, 0.5, 1.5, -1.0, 0.25];
    let q = runtime
        .tensor_from_f32_slice([num_heads, head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([kv_len * num_kv_heads, head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([kv_len * num_kv_heads, head_dim], &v_values)
        .expect("create v");

    let output = runtime
        .decode_attention_f32(
            &q,
            &k,
            &v,
            DecodeAttentionF32Dispatch {
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
            },
        )
        .expect("run decode attention");

    assert_eq!(output.shape().dims(), &[num_heads, head_dim]);
    let actual = output.read_f32().expect("read attention output");
    let expected = reference_decode_attention(
        &q_values,
        &k_values,
        &v_values,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
    );
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn decode_attention_f32_matches_reference_for_large_kv_cache() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let kv_len = 300;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 8;
    let q_values = patterned_values(num_heads * head_dim, 0.025);
    let k_values = patterned_values(kv_len * num_kv_heads * head_dim, 0.0125);
    let v_values = patterned_values(kv_len * num_kv_heads * head_dim, 0.0175);
    let q = runtime
        .tensor_from_f32_slice([num_heads, head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([kv_len * num_kv_heads, head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([kv_len * num_kv_heads, head_dim], &v_values)
        .expect("create v");

    let output = runtime
        .decode_attention_f32(
            &q,
            &k,
            &v,
            DecodeAttentionF32Dispatch {
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
            },
        )
        .expect("run decode attention");

    let actual = output.read_f32().expect("read attention output");
    let expected = reference_decode_attention(
        &q_values,
        &k_values,
        &v_values,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
    );
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn decode_attention_f32_matches_reference_after_cached_score_limit() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let kv_len = 4097;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 16;
    let q_values = patterned_values(num_heads * head_dim, 0.025);
    let k_values = patterned_values(kv_len * num_kv_heads * head_dim, 0.0125);
    let v_values = patterned_values(kv_len * num_kv_heads * head_dim, 0.0175);
    let q = runtime
        .tensor_from_f32_slice([num_heads, head_dim], &q_values)
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([kv_len * num_kv_heads, head_dim], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([kv_len * num_kv_heads, head_dim], &v_values)
        .expect("create v");

    let output = runtime
        .decode_attention_f32(
            &q,
            &k,
            &v,
            DecodeAttentionF32Dispatch {
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
            },
        )
        .expect("run decode attention");

    let actual = output.read_f32().expect("read attention output");
    let expected = reference_decode_attention(
        &q_values,
        &k_values,
        &v_values,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
    );
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn decode_attention_f32_avoids_scalar_fallback_after_cached_score_limit() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 16;
    let below_limit = 4096;
    let above_limit = 4097;
    let q_values = patterned_values(num_heads * head_dim, 0.025);
    let below_k_values = patterned_values(below_limit * num_kv_heads * head_dim, 0.0125);
    let below_v_values = patterned_values(below_limit * num_kv_heads * head_dim, 0.0175);
    let above_k_values = patterned_values(above_limit * num_kv_heads * head_dim, 0.0125);
    let above_v_values = patterned_values(above_limit * num_kv_heads * head_dim, 0.0175);
    let q = runtime
        .tensor_from_f32_slice([num_heads, head_dim], &q_values)
        .expect("create q");
    let below_k = runtime
        .tensor_from_f32_slice([below_limit * num_kv_heads, head_dim], &below_k_values)
        .expect("create below-limit k");
    let below_v = runtime
        .tensor_from_f32_slice([below_limit * num_kv_heads, head_dim], &below_v_values)
        .expect("create below-limit v");
    let above_k = runtime
        .tensor_from_f32_slice([above_limit * num_kv_heads, head_dim], &above_k_values)
        .expect("create above-limit k");
    let above_v = runtime
        .tensor_from_f32_slice([above_limit * num_kv_heads, head_dim], &above_v_values)
        .expect("create above-limit v");

    let below_dispatch = DecodeAttentionF32Dispatch {
        kv_len: below_limit,
        num_heads,
        num_kv_heads,
        head_dim,
    };
    let above_dispatch = DecodeAttentionF32Dispatch {
        kv_len: above_limit,
        num_heads,
        num_kv_heads,
        head_dim,
    };
    runtime
        .decode_attention_f32(&q, &below_k, &below_v, below_dispatch)
        .expect("warm below-limit decode");
    runtime
        .decode_attention_f32(&q, &above_k, &above_v, above_dispatch)
        .expect("warm above-limit decode");

    let below_elapsed = timed_decode_attention(&runtime, &q, &below_k, &below_v, below_dispatch);
    let above_elapsed = timed_decode_attention(&runtime, &q, &above_k, &above_v, above_dispatch);
    let allowed = below_elapsed.mul_f64(8.0);

    assert!(
        above_elapsed <= allowed,
        "kv_len=4097 decode should avoid scalar fallback: below={below_elapsed:?} above={above_elapsed:?} allowed={allowed:?}"
    );
}

#[test]
fn metal_f32_kv_cache_appends_tensors_and_decode_reads_current_prefix() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let num_heads = 2;
    let num_kv_heads = 1;
    let head_dim = 2;
    let mut cache = runtime
        .alloc_f32_kv_cache(3, num_kv_heads, head_dim)
        .expect("allocate kv cache");
    let first_k = [0.5_f32, 1.0];
    let first_v = [1.0_f32, -2.0];
    let second_k = [-1.0_f32, 0.25];
    let second_v = [0.5_f32, 1.5];
    let first_k_tensor = runtime
        .tensor_from_f32_slice([num_kv_heads, head_dim], &first_k)
        .expect("create first k");
    let first_v_tensor = runtime
        .tensor_from_f32_slice([num_kv_heads, head_dim], &first_v)
        .expect("create first v");

    runtime
        .append_f32_kv_cache(&mut cache, &first_k_tensor, &first_v_tensor)
        .expect("append first kv");

    assert_eq!(cache.seq_len(), 1);
    assert_eq!(cache.read_k_f32().expect("read first k"), first_k);
    assert_eq!(cache.read_v_f32().expect("read first v"), first_v);

    let second_k_tensor = runtime
        .tensor_from_f32_slice([num_kv_heads, head_dim], &second_k)
        .expect("create second k");
    let second_v_tensor = runtime
        .tensor_from_f32_slice([num_kv_heads, head_dim], &second_v)
        .expect("create second v");
    runtime
        .append_f32_kv_cache(&mut cache, &second_k_tensor, &second_v_tensor)
        .expect("append second kv");

    assert_eq!(cache.seq_len(), 2);
    assert_eq!(
        cache.read_k_f32().expect("read cached k"),
        [first_k, second_k].concat()
    );
    assert_eq!(
        cache.read_v_f32().expect("read cached v"),
        [first_v, second_v].concat()
    );

    let q_values = [0.25_f32, -1.0, 1.5, 0.75];
    let q = runtime
        .tensor_from_f32_slice([num_heads, head_dim], &q_values)
        .expect("create q");
    let output = runtime
        .decode_attention_f32_cached(&q, &cache, num_heads)
        .expect("decode from cache");

    let actual = output.read_f32().expect("read cached decode output");
    let expected = reference_decode_attention(
        &q_values,
        &cache.read_k_f32().expect("read expected k"),
        &cache.read_v_f32().expect("read expected v"),
        cache.seq_len(),
        num_heads,
        num_kv_heads,
        head_dim,
    );
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn add_f32_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let left_values = [1.0_f32, -2.0, 0.5, 3.0, -0.25, 0.75];
    let right_values = [0.5_f32, 1.5, -2.0, 0.25, 3.0, -4.0];
    let left = runtime
        .tensor_from_f32_slice([2, 3], &left_values)
        .expect("create left");
    let right = runtime
        .tensor_from_f32_slice([2, 3], &right_values)
        .expect("create right");

    let output = runtime.add_f32(&left, &right).expect("run add");

    assert_eq!(output.shape().dims(), &[2, 3]);
    assert_eq!(output.dtype(), DType::F32);
    let actual = output.read_f32().expect("read output");
    let expected = left_values
        .iter()
        .zip(right_values.iter())
        .map(|(left, right)| left + right)
        .collect::<Vec<_>>();
    assert_close(&actual, &expected, 1.0e-6);
}

#[test]
fn add_f32_rejects_shape_mismatch() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let left = runtime
        .tensor_from_f32_slice([2, 3], &[0.0_f32; 6])
        .expect("create left");
    let right = runtime
        .tensor_from_f32_slice([3, 2], &[0.0_f32; 6])
        .expect("create right");

    let error = runtime
        .add_f32(&left, &right)
        .expect_err("shape mismatch should fail");

    assert!(
        error.to_string().contains("elementwise shape"),
        "unexpected error: {error}"
    );
}

#[test]
fn tensor_rejects_shape_value_count_mismatch() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let error = runtime
        .tensor_from_f32_slice([2, 3], &[1.0_f32, 2.0])
        .expect_err("shape mismatch should fail");

    assert!(
        error.to_string().contains("shape element count"),
        "unexpected error: {error}"
    );
}

#[test]
fn linear_f32_rejects_incompatible_shapes() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input = runtime
        .tensor_from_f32_slice([2, 3], &[0.0_f32; 6])
        .expect("create input");
    let weight = runtime
        .tensor_from_f32_slice([4, 2], &[0.0_f32; 8])
        .expect("create weight");
    let error = runtime
        .linear_f32(&input, &weight, None)
        .expect_err("incompatible linear shapes should fail");

    assert!(
        error.to_string().contains("linear input features"),
        "unexpected error: {error}"
    );
}

fn timed_decode_attention(
    runtime: &MetalRuntime,
    q: &ironspark_runtime::tensor::Tensor<'_>,
    k: &ironspark_runtime::tensor::Tensor<'_>,
    v: &ironspark_runtime::tensor::Tensor<'_>,
    dispatch: DecodeAttentionF32Dispatch,
) -> Duration {
    let started = Instant::now();
    runtime
        .decode_attention_f32(q, k, v, dispatch)
        .expect("run timed decode attention");
    started.elapsed()
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else if value < -20.0 {
        value.exp()
    } else {
        (1.0 + value.exp()).ln()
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

fn reference_gated_delta(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    dispatch: GatedDeltaF32Dispatch,
) -> Vec<f32> {
    let repeat = dispatch.num_value_heads / dispatch.num_key_heads;
    let mut state =
        vec![0.0_f32; dispatch.num_value_heads * dispatch.value_head_dim * dispatch.key_head_dim];
    let mut output =
        vec![0.0_f32; dispatch.seq_len * dispatch.num_value_heads * dispatch.value_head_dim];

    for token in 0..dispatch.seq_len {
        for value_head in 0..dispatch.num_value_heads {
            let key_head = value_head / repeat;
            let a_value = a[token * dispatch.num_value_heads + value_head];
            let b_value = b[token * dispatch.num_value_heads + value_head];
            let g = (-(a_log[value_head].exp() * softplus(a_value + dt_bias[value_head]))).exp();
            let beta = sigmoid(b_value);

            for value_dim in 0..dispatch.value_head_dim {
                for key_dim in 0..dispatch.key_head_dim {
                    let state_index = (value_head * dispatch.value_head_dim + value_dim)
                        * dispatch.key_head_dim
                        + key_dim;
                    state[state_index] *= g;
                }

                let mut kv_mem = 0.0_f32;
                for key_dim in 0..dispatch.key_head_dim {
                    let state_index = (value_head * dispatch.value_head_dim + value_dim)
                        * dispatch.key_head_dim
                        + key_dim;
                    let k_index = (token * dispatch.num_key_heads + key_head)
                        * dispatch.key_head_dim
                        + key_dim;
                    kv_mem += state[state_index] * k[k_index];
                }

                let v_index = (token * dispatch.num_value_heads + value_head)
                    * dispatch.value_head_dim
                    + value_dim;
                let delta = (v[v_index] - kv_mem) * beta;
                for key_dim in 0..dispatch.key_head_dim {
                    let state_index = (value_head * dispatch.value_head_dim + value_dim)
                        * dispatch.key_head_dim
                        + key_dim;
                    let k_index = (token * dispatch.num_key_heads + key_head)
                        * dispatch.key_head_dim
                        + key_dim;
                    state[state_index] += k[k_index] * delta;
                }

                let mut output_value = 0.0_f32;
                for key_dim in 0..dispatch.key_head_dim {
                    let state_index = (value_head * dispatch.value_head_dim + value_dim)
                        * dispatch.key_head_dim
                        + key_dim;
                    let q_index = (token * dispatch.num_key_heads + key_head)
                        * dispatch.key_head_dim
                        + key_dim;
                    output_value += state[state_index] * q[q_index];
                }
                output[v_index] = output_value;
            }
        }
    }

    output
}

fn reference_gated_delta_final_state(
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    dispatch: GatedDeltaF32Dispatch,
) -> Vec<f32> {
    let repeat = dispatch.num_value_heads / dispatch.num_key_heads;
    let mut state =
        vec![0.0_f32; dispatch.num_value_heads * dispatch.value_head_dim * dispatch.key_head_dim];

    for token in 0..dispatch.seq_len {
        for value_head in 0..dispatch.num_value_heads {
            let key_head = value_head / repeat;
            let a_value = a[token * dispatch.num_value_heads + value_head];
            let b_value = b[token * dispatch.num_value_heads + value_head];
            let g = (-(a_log[value_head].exp() * softplus(a_value + dt_bias[value_head]))).exp();
            let beta = sigmoid(b_value);

            for value_dim in 0..dispatch.value_head_dim {
                for key_dim in 0..dispatch.key_head_dim {
                    let state_index = (value_head * dispatch.value_head_dim + value_dim)
                        * dispatch.key_head_dim
                        + key_dim;
                    state[state_index] *= g;
                }

                let mut kv_mem = 0.0_f32;
                for key_dim in 0..dispatch.key_head_dim {
                    let state_index = (value_head * dispatch.value_head_dim + value_dim)
                        * dispatch.key_head_dim
                        + key_dim;
                    let k_index = (token * dispatch.num_key_heads + key_head)
                        * dispatch.key_head_dim
                        + key_dim;
                    kv_mem += state[state_index] * k[k_index];
                }

                let v_index = (token * dispatch.num_value_heads + value_head)
                    * dispatch.value_head_dim
                    + value_dim;
                let delta = (v[v_index] - kv_mem) * beta;
                for key_dim in 0..dispatch.key_head_dim {
                    let state_index = (value_head * dispatch.value_head_dim + value_dim)
                        * dispatch.key_head_dim
                        + key_dim;
                    let k_index = (token * dispatch.num_key_heads + key_head)
                        * dispatch.key_head_dim
                        + key_dim;
                    state[state_index] += k[k_index] * delta;
                }
            }
        }
    }

    state
}

fn reference_rope_mlx_nontraditional(
    input: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
) -> Vec<f32> {
    reference_rope_mlx_nontraditional_with_offset(
        input, seq_len, num_heads, head_dim, rotary_dim, theta, 0,
    )
}

fn reference_rope_mlx_nontraditional_with_offset(
    input: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    position_offset: usize,
) -> Vec<f32> {
    let mut output = input.to_vec();
    let half_rotary = rotary_dim / 2;
    for token in 0..seq_len {
        for head in 0..num_heads {
            let base = (token * num_heads + head) * head_dim;
            for pair in 0..half_rotary {
                let inv_freq = theta.powf(-(pair as f32) / half_rotary as f32);
                let angle = (position_offset + token) as f32 * inv_freq;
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

fn reference_decode_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0_f32; q.len()];
    let scale = (head_dim as f32).sqrt().recip();
    for head in 0..num_heads {
        let kv_head = head * num_kv_heads / num_heads;
        let q_base = head * head_dim;
        let mut max_score = f32::NEG_INFINITY;
        for key_pos in 0..kv_len {
            let k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            let mut score = 0.0_f32;
            for dim in 0..head_dim {
                score += q[q_base + dim] * k[k_base + dim];
            }
            max_score = max_score.max(score * scale);
        }
        let mut denominator = 0.0_f32;
        for key_pos in 0..kv_len {
            let k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            let mut score = 0.0_f32;
            for dim in 0..head_dim {
                score += q[q_base + dim] * k[k_base + dim];
            }
            denominator += ((score * scale) - max_score).exp();
        }
        for dim in 0..head_dim {
            let mut weighted_sum = 0.0_f32;
            for key_pos in 0..kv_len {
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
    output
}

fn patterned_values(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let centered = (index % 23) as f32 - 11.0;
            centered * scale
        })
        .collect()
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
