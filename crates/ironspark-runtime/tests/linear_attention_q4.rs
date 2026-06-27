#![cfg(feature = "metal")]

use ironspark_runtime::backend::metal::{
    LinearAttentionQ4F32BlockWeights, LinearAttentionQ4F32Dispatch,
    LinearAttentionQ4F32PrefillEncodeInputs, MetalRuntime,
};
use ironspark_runtime::quant::Q4AffineMatrix;

#[test]
fn linear_attention_q4_prefill_mlp_concat_matches_individual_prefill() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 64;
    let hidden_size = 512;
    let num_key_heads = 1;
    let num_value_heads = 16;
    let key_head_dim = 64;
    let value_head_dim = 32;
    let qkv_features = num_key_heads * key_head_dim * 2 + num_value_heads * value_head_dim;
    let value_features = num_value_heads * value_head_dim;
    let conv_kernel_dim = 2;
    let intermediate_size = 512;
    let group_size = 64;
    let input = runtime
        .tensor_from_f32_slice(
            [seq_len, hidden_size],
            &patterned_f32(seq_len * hidden_size, 0.004),
        )
        .expect("create input");
    let input_norm = runtime
        .tensor_from_f32_slice([hidden_size], &filled_f32(hidden_size, 1.0))
        .expect("create input norm");
    let post_norm = runtime
        .tensor_from_f32_slice([hidden_size], &filled_f32(hidden_size, 0.9))
        .expect("create post norm");
    let a_log = runtime
        .tensor_from_f32_slice([num_value_heads], &filled_f32(num_value_heads, -0.2))
        .expect("create a_log");
    let conv1d_weight = runtime
        .tensor_from_f32_slice(
            [qkv_features, conv_kernel_dim, 1],
            &patterned_f32(qkv_features * conv_kernel_dim, 0.002),
        )
        .expect("create conv1d weight");
    let dt_bias = runtime
        .tensor_from_f32_slice([num_value_heads], &filled_f32(num_value_heads, 0.01))
        .expect("create dt_bias");
    let linear_attn_norm = runtime
        .tensor_from_f32_slice([value_head_dim], &filled_f32(value_head_dim, 1.0))
        .expect("create linear attention norm");
    let q_norm = runtime
        .tensor_from_f32_slice([key_head_dim], &filled_f32(key_head_dim, 1.0))
        .expect("create q norm");
    let k_norm = runtime
        .tensor_from_f32_slice([key_head_dim], &filled_f32(key_head_dim, 1.0))
        .expect("create k norm");

    let in_proj_qkv_matrix = patterned_q4_matrix(qkv_features, hidden_size, group_size, 3);
    let in_proj_z_matrix = patterned_q4_matrix(value_features, hidden_size, group_size, 5);
    let in_proj_a_matrix = patterned_q4_matrix(num_value_heads, hidden_size, group_size, 7);
    let in_proj_b_matrix = patterned_q4_matrix(num_value_heads, hidden_size, group_size, 11);
    let out_proj_matrix = patterned_q4_matrix(hidden_size, value_features, group_size, 13);
    let gate_matrix = patterned_q4_matrix(intermediate_size, hidden_size, group_size, 17);
    let up_matrix = patterned_q4_matrix(intermediate_size, hidden_size, group_size, 19);
    let down_matrix = patterned_q4_matrix(hidden_size, intermediate_size, group_size, 23);

    let in_proj_qkv = runtime
        .upload_q4_affine(&in_proj_qkv_matrix)
        .expect("upload qkv");
    let in_proj_z = runtime
        .upload_q4_affine(&in_proj_z_matrix)
        .expect("upload z");
    let in_proj_a = runtime
        .upload_q4_affine(&in_proj_a_matrix)
        .expect("upload a");
    let in_proj_b = runtime
        .upload_q4_affine(&in_proj_b_matrix)
        .expect("upload b");
    let in_proj_concat = runtime
        .upload_q4_f16_concat(&[
            &in_proj_qkv_matrix,
            &in_proj_z_matrix,
            &in_proj_a_matrix,
            &in_proj_b_matrix,
        ])
        .expect("upload input projections concat");
    let out_proj = runtime
        .upload_q4_affine(&out_proj_matrix)
        .expect("upload out");
    let mlp_gate = runtime.upload_q4_affine(&gate_matrix).expect("upload gate");
    let mlp_up = runtime.upload_q4_affine(&up_matrix).expect("upload up");
    let mlp_gate_up = runtime
        .upload_q4_f16_concat(&[&gate_matrix, &up_matrix])
        .expect("upload gate/up concat");
    let mlp_down = runtime.upload_q4_affine(&down_matrix).expect("upload down");

    let base_block = LinearAttentionQ4F32BlockWeights {
        in_proj_qkv: &in_proj_qkv,
        in_proj_z: &in_proj_z,
        in_proj_a: &in_proj_a,
        in_proj_b: &in_proj_b,
        in_proj_concat: None,
        out_proj: &out_proj,
        mlp_gate_proj: &mlp_gate,
        mlp_up_proj: &mlp_up,
        mlp_gate_up_proj: None,
        mlp_down_proj: &mlp_down,
        input_layernorm_weight: &input_norm,
        post_attention_layernorm_weight: &post_norm,
        a_log: &a_log,
        conv1d_weight: &conv1d_weight,
        dt_bias: &dt_bias,
        linear_attn_norm_weight: &linear_attn_norm,
        q_norm_weight: &q_norm,
        k_norm_weight: &k_norm,
    };
    let concat_block = LinearAttentionQ4F32BlockWeights {
        in_proj_concat: Some(&in_proj_concat),
        mlp_gate_up_proj: Some(&mlp_gate_up),
        ..base_block
    };
    let dispatch = LinearAttentionQ4F32Dispatch {
        hidden_size,
        num_key_heads,
        num_value_heads,
        key_head_dim,
        value_head_dim,
        qkv_features,
        value_features,
        conv_kernel_dim,
        rms_norm_epsilon: 1.0e-6,
    };

    let state_zeros = vec![0.0_f32; value_features * key_head_dim];
    let history_zeros = vec![0.0_f32; (conv_kernel_dim - 1) * qkv_features];
    let old_state = runtime
        .tensor_from_f32_slice([value_features, key_head_dim], &state_zeros)
        .expect("create old state");
    let old_history = runtime
        .tensor_from_f32_slice([conv_kernel_dim - 1, qkv_features], &history_zeros)
        .expect("create old history");
    let old_output = runtime
        .empty_f32([seq_len, hidden_size])
        .expect("create old output");
    let old_scratch = runtime
        .linear_attention_q4_prefill_scratch(&input, base_block, &old_state, &old_history, dispatch)
        .expect("allocate old scratch");
    let mut commands = runtime.begin_commands().expect("begin old commands");
    runtime
        .encode_linear_attention_q4_block_prefill_fused_with_scratch_and_state(
            &mut commands,
            LinearAttentionQ4F32PrefillEncodeInputs {
                input: &input,
                output: &old_output,
                weights: base_block,
                recurrent_state: &old_state,
                conv_history: &old_history,
                dispatch,
                scratch: &old_scratch,
            },
        )
        .expect("encode old block");
    commands.commit_and_wait().expect("run old block");

    let new_state = runtime
        .tensor_from_f32_slice([value_features, key_head_dim], &state_zeros)
        .expect("create new state");
    let new_history = runtime
        .tensor_from_f32_slice([conv_kernel_dim - 1, qkv_features], &history_zeros)
        .expect("create new history");
    let new_output = runtime
        .empty_f32([seq_len, hidden_size])
        .expect("create new output");
    let new_scratch = runtime
        .linear_attention_q4_prefill_scratch(
            &input,
            concat_block,
            &new_state,
            &new_history,
            dispatch,
        )
        .expect("allocate concat scratch");
    let mut commands = runtime.begin_commands().expect("begin concat commands");
    runtime
        .encode_linear_attention_q4_block_prefill_fused_with_scratch_and_state(
            &mut commands,
            LinearAttentionQ4F32PrefillEncodeInputs {
                input: &input,
                output: &new_output,
                weights: concat_block,
                recurrent_state: &new_state,
                conv_history: &new_history,
                dispatch,
                scratch: &new_scratch,
            },
        )
        .expect("encode concat block");
    commands.commit_and_wait().expect("run concat block");

    assert_close(
        &new_output.read_f32().expect("read concat output"),
        &old_output.read_f32().expect("read old output"),
        1.0e-2,
    );
    assert_close(
        &new_state.read_f32().expect("read new state"),
        &old_state.read_f32().expect("read old state"),
        1.0e-2,
    );
    assert_close(
        &new_history.read_f32().expect("read new history"),
        &old_history.read_f32().expect("read old history"),
        1.0e-2,
    );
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
        .map(|index| ((index % 13) as f32 - 6.0) * 0.00002)
        .collect::<Vec<_>>();
    let biases = (0..group_count)
        .map(|index| ((index % 17) as f32 - 8.0) * 0.00005)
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

fn patterned_f32(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| ((index % 29) as f32 - 14.0) * scale)
        .collect()
}

fn filled_f32(len: usize, value: f32) -> Vec<f32> {
    vec![value; len]
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        let allowed = tolerance.max(expected.abs() * tolerance);
        assert!(
            (actual - expected).abs() <= allowed,
            "mismatch at {index}: expected {expected}, got {actual}, allowed {allowed}"
        );
    }
}
