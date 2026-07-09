#![cfg(feature = "metal")]

use ironspark_runtime::backend::metal::{
    FullAttentionQ4F32BlockWeights, FullAttentionQ4F32CoreWeights, FullAttentionQ4F32Dispatch,
    MetalRuntime,
};
use ironspark_runtime::quant::Q4AffineMatrix;

#[test]
fn full_attention_q4_scratch_matches_allocating_paths() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 2;
    let hidden_size = 512;
    let num_attention_heads = 4;
    let num_key_value_heads = 1;
    let head_dim = 128;
    let intermediate_size = 512;
    let group_size = 64;
    let input = runtime
        .tensor_from_f32_slice(
            [seq_len, hidden_size],
            &patterned_f32(seq_len * hidden_size, 0.01),
        )
        .expect("create input");
    let input_norm = runtime
        .tensor_from_f32_slice([hidden_size], &filled_f32(hidden_size, 1.0))
        .expect("create input norm");
    let post_norm = runtime
        .tensor_from_f32_slice([hidden_size], &filled_f32(hidden_size, 0.9))
        .expect("create post norm");
    let q_norm = runtime
        .tensor_from_f32_slice([head_dim], &filled_f32(head_dim, 1.1))
        .expect("create q norm");
    let k_norm = runtime
        .tensor_from_f32_slice([head_dim], &filled_f32(head_dim, 0.95))
        .expect("create k norm");
    let q_proj = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            num_attention_heads * 2 * head_dim,
            hidden_size,
            group_size,
            3,
        ))
        .expect("upload q proj");
    let k_proj = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            num_key_value_heads * head_dim,
            hidden_size,
            group_size,
            5,
        ))
        .expect("upload k proj");
    let v_proj = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            num_key_value_heads * head_dim,
            hidden_size,
            group_size,
            7,
        ))
        .expect("upload v proj");
    let o_proj = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            hidden_size,
            hidden_size,
            group_size,
            11,
        ))
        .expect("upload o proj");
    let mlp_gate = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            intermediate_size,
            hidden_size,
            group_size,
            13,
        ))
        .expect("upload mlp gate");
    let mlp_up = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            intermediate_size,
            hidden_size,
            group_size,
            17,
        ))
        .expect("upload mlp up");
    let mlp_down = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            hidden_size,
            intermediate_size,
            group_size,
            19,
        ))
        .expect("upload mlp down");
    let core = FullAttentionQ4F32CoreWeights {
        q_proj: &q_proj,
        k_proj: &k_proj,
        v_proj: &v_proj,
        qkv_proj: None,
        o_proj: &o_proj,
        input_layernorm_weight: &input_norm,
        q_norm_weight: &q_norm,
        k_norm_weight: &k_norm,
    };
    let block = FullAttentionQ4F32BlockWeights {
        core,
        post_attention_layernorm_weight: &post_norm,
        mlp_gate_proj: &mlp_gate,
        mlp_up_proj: &mlp_up,
        mlp_gate_up_proj: None,
        mlp_down_proj: &mlp_down,
    };
    let dispatch = FullAttentionQ4F32Dispatch {
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim: 64,
        rope_theta: 10_000.0,
        rms_norm_epsilon: 1.0e-6,
    };
    let scratch = runtime
        .full_attention_q4_scratch(&input, block, dispatch)
        .expect("allocate scratch");
    assert_eq!(scratch.seq_len(), seq_len);
    assert_eq!(
        scratch.key().shape().dims(),
        &[seq_len * num_key_value_heads, head_dim]
    );
    assert_eq!(
        scratch.value().shape().dims(),
        &[seq_len * num_key_value_heads, head_dim]
    );

    let residual_scratch = runtime
        .full_attention_q4_residual_fused_with_scratch(&input, core, dispatch, &scratch)
        .expect("run scratch residual")
        .read_f32()
        .expect("read scratch residual");
    let residual_allocating = runtime
        .full_attention_q4_residual_fused(&input, core, dispatch)
        .expect("run allocating residual")
        .read_f32()
        .expect("read allocating residual");
    assert_close(&residual_scratch, &residual_allocating, 1.0e-5);

    let block_scratch = runtime
        .full_attention_q4_block_fused_with_scratch(&input, block, dispatch, &scratch)
        .expect("run scratch block")
        .read_f32()
        .expect("read scratch block");
    let block_allocating = runtime
        .full_attention_q4_block_fused(&input, block, dispatch)
        .expect("run allocating block")
        .read_f32()
        .expect("read allocating block");
    assert_close(&block_scratch, &block_allocating, 1.0e-5);
}

#[test]
fn full_attention_q4_concat_prefill_matches_individual_prefill() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 64;
    let hidden_size = 512;
    let num_attention_heads = 4;
    let num_key_value_heads = 1;
    let head_dim = 128;
    let intermediate_size = 512;
    let group_size = 64;
    let input = runtime
        .tensor_from_f32_slice(
            [seq_len, hidden_size],
            &patterned_f32(seq_len * hidden_size, 0.005),
        )
        .expect("create input");
    let input_norm = runtime
        .tensor_from_f32_slice([hidden_size], &filled_f32(hidden_size, 1.0))
        .expect("create input norm");
    let post_norm = runtime
        .tensor_from_f32_slice([hidden_size], &filled_f32(hidden_size, 0.9))
        .expect("create post norm");
    let q_norm = runtime
        .tensor_from_f32_slice([head_dim], &filled_f32(head_dim, 1.1))
        .expect("create q norm");
    let k_norm = runtime
        .tensor_from_f32_slice([head_dim], &filled_f32(head_dim, 0.95))
        .expect("create k norm");

    let q_matrix = patterned_q4_matrix(
        num_attention_heads * 2 * head_dim,
        hidden_size,
        group_size,
        3,
    );
    let k_matrix = patterned_q4_matrix(num_key_value_heads * head_dim, hidden_size, group_size, 5);
    let v_matrix = patterned_q4_matrix(num_key_value_heads * head_dim, hidden_size, group_size, 7);
    let o_matrix = patterned_q4_matrix(hidden_size, hidden_size, group_size, 11);
    let gate_matrix = patterned_q4_matrix(intermediate_size, hidden_size, group_size, 13);
    let up_matrix = patterned_q4_matrix(intermediate_size, hidden_size, group_size, 17);
    let down_matrix = patterned_q4_matrix(hidden_size, intermediate_size, group_size, 19);

    let q_proj = runtime.upload_q4_affine(&q_matrix).expect("upload q proj");
    let k_proj = runtime.upload_q4_affine(&k_matrix).expect("upload k proj");
    let v_proj = runtime.upload_q4_affine(&v_matrix).expect("upload v proj");
    let qkv_proj = runtime
        .upload_q4_f16_concat(&[&q_matrix, &k_matrix, &v_matrix])
        .expect("upload qkv concat");
    let o_proj = runtime.upload_q4_affine(&o_matrix).expect("upload o proj");
    let mlp_gate = runtime
        .upload_q4_affine(&gate_matrix)
        .expect("upload mlp gate");
    let mlp_up = runtime.upload_q4_affine(&up_matrix).expect("upload mlp up");
    let mlp_gate_up = runtime
        .upload_q4_f16_concat(&[&gate_matrix, &up_matrix])
        .expect("upload mlp gate/up concat");
    let mlp_down = runtime
        .upload_q4_affine(&down_matrix)
        .expect("upload mlp down");

    let old_core = FullAttentionQ4F32CoreWeights {
        q_proj: &q_proj,
        k_proj: &k_proj,
        v_proj: &v_proj,
        qkv_proj: None,
        o_proj: &o_proj,
        input_layernorm_weight: &input_norm,
        q_norm_weight: &q_norm,
        k_norm_weight: &k_norm,
    };
    let new_core = FullAttentionQ4F32CoreWeights {
        qkv_proj: Some(&qkv_proj),
        ..old_core
    };
    let old_block = FullAttentionQ4F32BlockWeights {
        core: old_core,
        post_attention_layernorm_weight: &post_norm,
        mlp_gate_proj: &mlp_gate,
        mlp_up_proj: &mlp_up,
        mlp_gate_up_proj: None,
        mlp_down_proj: &mlp_down,
    };
    let new_block = FullAttentionQ4F32BlockWeights {
        core: new_core,
        mlp_gate_up_proj: Some(&mlp_gate_up),
        ..old_block
    };
    let dispatch = FullAttentionQ4F32Dispatch {
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim: 64,
        rope_theta: 10_000.0,
        rms_norm_epsilon: 1.0e-6,
    };
    let old_scratch = runtime
        .full_attention_q4_scratch(&input, old_block, dispatch)
        .expect("allocate old scratch");
    let new_scratch = runtime
        .full_attention_q4_scratch(&input, new_block, dispatch)
        .expect("allocate new scratch");

    let old_residual = runtime
        .full_attention_q4_residual_fused_with_scratch(&input, old_core, dispatch, &old_scratch)
        .expect("run old residual")
        .read_f32()
        .expect("read old residual");
    let new_residual = runtime
        .full_attention_q4_residual_fused_with_scratch(&input, new_core, dispatch, &new_scratch)
        .expect("run concat residual")
        .read_f32()
        .expect("read concat residual");
    assert_close(&new_residual, &old_residual, 1.0e-4);

    let old_block_output = runtime
        .full_attention_q4_block_fused_with_scratch(&input, old_block, dispatch, &old_scratch)
        .expect("run old block")
        .read_f32()
        .expect("read old block");
    let new_block_output = runtime
        .full_attention_q4_block_fused_with_scratch(&input, new_block, dispatch, &new_scratch)
        .expect("run concat block")
        .read_f32()
        .expect("read concat block");
    assert_close(&new_block_output, &old_block_output, 1.0e-4);
}

#[test]
fn full_attention_q4_residual_accepts_seq_len_above_4096() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 4097;
    let hidden_size = 64;
    let num_attention_heads = 1;
    let num_key_value_heads = 1;
    let head_dim = 16;
    let group_size = 16;
    let input = runtime
        .tensor_from_f32_slice(
            [seq_len, hidden_size],
            &patterned_f32(seq_len * hidden_size, 0.002),
        )
        .expect("create input");
    let input_norm = runtime
        .tensor_from_f32_slice([hidden_size], &filled_f32(hidden_size, 1.0))
        .expect("create input norm");
    let q_norm = runtime
        .tensor_from_f32_slice([head_dim], &filled_f32(head_dim, 1.1))
        .expect("create q norm");
    let k_norm = runtime
        .tensor_from_f32_slice([head_dim], &filled_f32(head_dim, 0.95))
        .expect("create k norm");
    let q_proj = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            num_attention_heads * 2 * head_dim,
            hidden_size,
            group_size,
            3,
        ))
        .expect("upload q proj");
    let k_proj = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            num_key_value_heads * head_dim,
            hidden_size,
            group_size,
            5,
        ))
        .expect("upload k proj");
    let v_proj = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            num_key_value_heads * head_dim,
            hidden_size,
            group_size,
            7,
        ))
        .expect("upload v proj");
    let o_proj = runtime
        .upload_q4_affine(&patterned_q4_matrix(
            hidden_size,
            num_attention_heads * head_dim,
            group_size,
            11,
        ))
        .expect("upload o proj");
    let core = FullAttentionQ4F32CoreWeights {
        q_proj: &q_proj,
        k_proj: &k_proj,
        v_proj: &v_proj,
        qkv_proj: None,
        o_proj: &o_proj,
        input_layernorm_weight: &input_norm,
        q_norm_weight: &q_norm,
        k_norm_weight: &k_norm,
    };
    let dispatch = FullAttentionQ4F32Dispatch {
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim: 16,
        rope_theta: 10_000.0,
        rms_norm_epsilon: 1.0e-6,
    };

    let output = runtime
        .full_attention_q4_residual_fused(&input, core, dispatch)
        .expect("run long residual")
        .read_f32()
        .expect("read long residual");

    assert_eq!(output.len(), seq_len * hidden_size);
    assert!(output.iter().all(|value| value.is_finite()));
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
        .map(|index| ((index % 13) as f32 - 6.0) * 0.0002)
        .collect::<Vec<_>>();
    let biases = (0..group_count)
        .map(|index| ((index % 17) as f32 - 8.0) * 0.001)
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
        assert!(
            (actual - expected).abs() <= tolerance,
            "mismatch at {index}: expected {expected}, got {actual}"
        );
    }
}
