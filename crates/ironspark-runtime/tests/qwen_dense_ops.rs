#![cfg(feature = "metal")]

use ironspark_runtime::backend::metal::{
    CausalAttentionF32Dispatch, DecodeAttentionF32Dispatch, MetalRuntime, RopeF32Dispatch,
};

const QWEN35_HIDDEN_SIZE: usize = 2560;
const QWEN35_INTERMEDIATE_SIZE: usize = 9216;
const QWEN35_ATTENTION_HEADS: usize = 16;
const QWEN35_KV_HEADS: usize = 4;
const QWEN35_HEAD_DIM: usize = 256;
const QWEN35_ROTARY_DIM: usize = 64;
const QWEN35_ROPE_THETA: f32 = 10_000_000.0;

#[test]
fn qwen35_rms_norm_profile_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let rows = 2;
    let input_values = patterned_values(rows * QWEN35_HIDDEN_SIZE, 0.03125);
    let weight_values = patterned_values(QWEN35_HIDDEN_SIZE, 0.01);
    let input = runtime
        .tensor_from_f32_slice([rows, QWEN35_HIDDEN_SIZE], &input_values)
        .expect("create input");
    let weight = runtime
        .tensor_from_f32_slice([QWEN35_HIDDEN_SIZE], &weight_values)
        .expect("create weight");

    let output = runtime
        .rms_norm_f32(&input, &weight, 1.0e-6)
        .expect("run qwen-size rms norm");

    let actual = output.read_f32().expect("read rms norm output");
    let expected = reference_rms_norm(&input_values, &weight_values, QWEN35_HIDDEN_SIZE, 1.0e-6);
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen35_rope_profile_matches_reference_with_position_offset() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 3;
    let position_offset = 17;
    let element_count = seq_len * QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let values = patterned_values(element_count, 0.00390625);
    let input = runtime
        .tensor_from_f32_slice([seq_len * QWEN35_ATTENTION_HEADS, QWEN35_HEAD_DIM], &values)
        .expect("create rope input");

    let output = runtime
        .rope_f32_with_position_offset(
            &input,
            RopeF32Dispatch {
                seq_len,
                num_heads: QWEN35_ATTENTION_HEADS,
                head_dim: QWEN35_HEAD_DIM,
                rotary_dim: QWEN35_ROTARY_DIM,
                theta: QWEN35_ROPE_THETA,
            },
            position_offset,
        )
        .expect("run qwen-size rope");

    let actual = output.read_f32().expect("read rope output");
    let expected = reference_rope_mlx_nontraditional_with_offset(
        &values,
        seq_len,
        QWEN35_ATTENTION_HEADS,
        QWEN35_HEAD_DIM,
        QWEN35_ROTARY_DIM,
        QWEN35_ROPE_THETA,
        position_offset,
    );
    assert_close(&actual, &expected, 1.0e-5);
}

#[test]
fn qwen35_causal_attention_profile_matches_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 4;
    let q_values = patterned_values(
        seq_len * QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM,
        0.00390625,
    );
    let k_values = patterned_values(seq_len * QWEN35_KV_HEADS * QWEN35_HEAD_DIM, 0.004);
    let v_values = patterned_values(seq_len * QWEN35_KV_HEADS * QWEN35_HEAD_DIM, 0.0045);
    let q = runtime
        .tensor_from_f32_slice(
            [seq_len * QWEN35_ATTENTION_HEADS, QWEN35_HEAD_DIM],
            &q_values,
        )
        .expect("create q");
    let k = runtime
        .tensor_from_f32_slice([seq_len * QWEN35_KV_HEADS, QWEN35_HEAD_DIM], &k_values)
        .expect("create k");
    let v = runtime
        .tensor_from_f32_slice([seq_len * QWEN35_KV_HEADS, QWEN35_HEAD_DIM], &v_values)
        .expect("create v");

    let output = runtime
        .causal_attention_f32(
            &q,
            &k,
            &v,
            CausalAttentionF32Dispatch {
                seq_len,
                num_heads: QWEN35_ATTENTION_HEADS,
                num_kv_heads: QWEN35_KV_HEADS,
                head_dim: QWEN35_HEAD_DIM,
            },
        )
        .expect("run qwen-size causal attention");

    let actual = output.read_f32().expect("read attention output");
    let expected = reference_causal_attention(
        &q_values,
        &k_values,
        &v_values,
        seq_len,
        QWEN35_ATTENTION_HEADS,
        QWEN35_KV_HEADS,
        QWEN35_HEAD_DIM,
    );
    assert_close(&actual, &expected, 1.0e-4);
}

#[test]
fn qwen35_cached_decode_attention_matches_reference_after_multi_token_append() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let kv_len = 64;
    let first_tokens = 5;
    let q_values = patterned_values(QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM, 0.00390625);
    let k_values = patterned_values(kv_len * QWEN35_KV_HEADS * QWEN35_HEAD_DIM, 0.004);
    let v_values = patterned_values(kv_len * QWEN35_KV_HEADS * QWEN35_HEAD_DIM, 0.0045);
    let q = runtime
        .tensor_from_f32_slice([QWEN35_ATTENTION_HEADS, QWEN35_HEAD_DIM], &q_values)
        .expect("create q");
    let mut cache = runtime
        .alloc_f32_kv_cache(kv_len, QWEN35_KV_HEADS, QWEN35_HEAD_DIM)
        .expect("allocate kv cache");

    let first_elements = first_tokens * QWEN35_KV_HEADS * QWEN35_HEAD_DIM;
    let first_k = runtime
        .tensor_from_f32_slice(
            [first_tokens * QWEN35_KV_HEADS, QWEN35_HEAD_DIM],
            &k_values[..first_elements],
        )
        .expect("create first k chunk");
    let first_v = runtime
        .tensor_from_f32_slice(
            [first_tokens * QWEN35_KV_HEADS, QWEN35_HEAD_DIM],
            &v_values[..first_elements],
        )
        .expect("create first v chunk");
    runtime
        .append_f32_kv_cache(&mut cache, &first_k, &first_v)
        .expect("append first chunk");

    let rest_tokens = kv_len - first_tokens;
    let rest_k = runtime
        .tensor_from_f32_slice(
            [rest_tokens * QWEN35_KV_HEADS, QWEN35_HEAD_DIM],
            &k_values[first_elements..],
        )
        .expect("create rest k chunk");
    let rest_v = runtime
        .tensor_from_f32_slice(
            [rest_tokens * QWEN35_KV_HEADS, QWEN35_HEAD_DIM],
            &v_values[first_elements..],
        )
        .expect("create rest v chunk");
    runtime
        .append_f32_kv_cache(&mut cache, &rest_k, &rest_v)
        .expect("append rest chunk");

    let output = runtime
        .decode_attention_f32_cached(&q, &cache, QWEN35_ATTENTION_HEADS)
        .expect("run cached decode attention");

    assert_eq!(cache.seq_len(), kv_len);
    assert_close(&cache.read_k_f32().expect("read cached k"), &k_values, 0.0);
    assert_close(&cache.read_v_f32().expect("read cached v"), &v_values, 0.0);
    let actual = output.read_f32().expect("read decode output");
    let expected = reference_decode_attention(
        &q_values,
        &k_values,
        &v_values,
        kv_len,
        QWEN35_ATTENTION_HEADS,
        QWEN35_KV_HEADS,
        QWEN35_HEAD_DIM,
    );
    assert_close(&actual, &expected, 1.0e-4);
}

#[test]
fn decode_attention_tiled_path_matches_reference_past_cached_score_limit() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let kv_len = 4097;
    let num_heads = 4;
    let num_kv_heads = 1;
    let head_dim = 64;
    let q_values = patterned_values(num_heads * head_dim, 0.00390625);
    let k_values = patterned_values(kv_len * num_kv_heads * head_dim, 0.004);
    let v_values = patterned_values(kv_len * num_kv_heads * head_dim, 0.0045);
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
        .expect("run tiled decode attention");

    let actual = output.read_f32().expect("read tiled decode output");
    let expected = reference_decode_attention(
        &q_values,
        &k_values,
        &v_values,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
    );
    assert_close(&actual, &expected, 1.0e-4);

    let mut cache = runtime
        .alloc_f32_kv_cache(kv_len, num_kv_heads, head_dim)
        .expect("allocate tiled kv cache");
    runtime
        .append_f32_kv_cache(&mut cache, &k, &v)
        .expect("append tiled kv cache");
    let cached_output = runtime
        .decode_attention_f32_cached(&q, &cache, num_heads)
        .expect("run cached tiled decode attention");
    let cached_actual = cached_output
        .read_f32()
        .expect("read cached tiled decode output");
    assert_close(&cached_actual, &expected, 1.0e-4);
}

#[test]
fn qwen35_elementwise_profiles_match_reference() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let seq_len = 2;
    let gate_values = patterned_values(seq_len * QWEN35_INTERMEDIATE_SIZE, 0.0125);
    let up_values = patterned_values(seq_len * QWEN35_INTERMEDIATE_SIZE, 0.011);
    let residual_values = patterned_values(seq_len * QWEN35_HIDDEN_SIZE, 0.02);
    let attention_values = patterned_values(seq_len * QWEN35_HIDDEN_SIZE, 0.015);

    let gate = runtime
        .tensor_from_f32_slice([seq_len, QWEN35_INTERMEDIATE_SIZE], &gate_values)
        .expect("create gate");
    let up = runtime
        .tensor_from_f32_slice([seq_len, QWEN35_INTERMEDIATE_SIZE], &up_values)
        .expect("create up");
    let residual = runtime
        .tensor_from_f32_slice([seq_len, QWEN35_HIDDEN_SIZE], &residual_values)
        .expect("create residual");
    let attention = runtime
        .tensor_from_f32_slice([seq_len, QWEN35_HIDDEN_SIZE], &attention_values)
        .expect("create attention");

    let swiglu = runtime.silu_mul_f32(&gate, &up).expect("run swiglu");
    let added = runtime.add_f32(&residual, &attention).expect("run add");

    let expected_swiglu = gate_values
        .iter()
        .zip(up_values.iter())
        .map(|(gate, up)| silu(*gate) * up)
        .collect::<Vec<_>>();
    let expected_add = residual_values
        .iter()
        .zip(attention_values.iter())
        .map(|(left, right)| left + right)
        .collect::<Vec<_>>();
    assert_close(
        &swiglu.read_f32().expect("read swiglu output"),
        &expected_swiglu,
        1.0e-6,
    );
    assert_close(
        &added.read_f32().expect("read add output"),
        &expected_add,
        1.0e-6,
    );
}

#[test]
fn qwen35_kv_cache_rejects_overflow_append() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let mut cache = runtime
        .alloc_f32_kv_cache(2, QWEN35_KV_HEADS, QWEN35_HEAD_DIM)
        .expect("allocate kv cache");
    let first_values = patterned_values(2 * QWEN35_KV_HEADS * QWEN35_HEAD_DIM, 0.004);
    let extra_values = patterned_values(QWEN35_KV_HEADS * QWEN35_HEAD_DIM, 0.005);
    let first_k = runtime
        .tensor_from_f32_slice([2 * QWEN35_KV_HEADS, QWEN35_HEAD_DIM], &first_values)
        .expect("create first k");
    let first_v = runtime
        .tensor_from_f32_slice([2 * QWEN35_KV_HEADS, QWEN35_HEAD_DIM], &first_values)
        .expect("create first v");
    let extra_k = runtime
        .tensor_from_f32_slice([QWEN35_KV_HEADS, QWEN35_HEAD_DIM], &extra_values)
        .expect("create extra k");
    let extra_v = runtime
        .tensor_from_f32_slice([QWEN35_KV_HEADS, QWEN35_HEAD_DIM], &extra_values)
        .expect("create extra v");

    runtime
        .append_f32_kv_cache(&mut cache, &first_k, &first_v)
        .expect("fill cache");
    let error = runtime
        .append_f32_kv_cache(&mut cache, &extra_k, &extra_v)
        .expect_err("overflow append should fail");

    assert!(
        error.to_string().contains("max_seq_len"),
        "unexpected error: {error}"
    );
}

fn patterned_values(count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|index| (((index % 23) as f32) - 11.0) * scale)
        .collect()
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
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

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "index {index}: actual={actual} expected={expected} tolerance={tolerance}"
        );
    }
}
