#include <metal_stdlib>

using namespace metal;

kernel void is_scale_f32(device const float *input [[buffer(0)]],
                         device float *output [[buffer(1)]],
                         constant float &scale [[buffer(2)]],
                         constant uint &count [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }
    output[gid] = input[gid] * scale;
}

kernel void is_silu_mul_f32(device const float *gate [[buffer(0)]],
                            device const float *up [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant uint &count [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }

    const float value = gate[gid];
    output[gid] = (value / (1.0f + exp(-value))) * up[gid];
}

kernel void is_sigmoid_mul_f32(device const float *gate [[buffer(0)]],
                               device const float *value [[buffer(1)]],
                               device float *output [[buffer(2)]],
                               constant uint &count [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }

    output[gid] = (1.0f / (1.0f + exp(-gate[gid]))) * value[gid];
}

kernel void is_depthwise_causal_conv1d_silu_f32(device const float *input [[buffer(0)]],
                                                device const float *weight [[buffer(1)]],
                                                device float *output [[buffer(2)]],
                                                constant uint &seq_len [[buffer(3)]],
                                                constant uint &channels [[buffer(4)]],
                                                constant uint &kernel_dim [[buffer(5)]],
                                                uint gid [[thread_position_in_grid]]) {
    const uint output_count = seq_len * channels;
    if (gid >= output_count) {
        return;
    }

    const uint channel = gid % channels;
    const uint token = gid / channels;
    float sum = 0.0f;
    for (uint kernel_index = 0; kernel_index < kernel_dim; ++kernel_index) {
        const uint conv_input_index = token + kernel_index;
        if (conv_input_index + 1 >= kernel_dim) {
            const uint source_token = conv_input_index + 1 - kernel_dim;
            if (source_token < seq_len) {
                sum += input[source_token * channels + channel] *
                       weight[channel * kernel_dim + kernel_index];
            }
        }
    }

    output[gid] = sum / (1.0f + exp(-sum));
}

kernel void is_linear_attention_decode_conv1d_silu_f32(device const float *current [[buffer(0)]],
                                                       device float *history [[buffer(1)]],
                                                       device const float *weight [[buffer(2)]],
                                                       device float *output [[buffer(3)]],
                                                       constant uint &channels [[buffer(4)]],
                                                       constant uint &kernel_dim [[buffer(5)]],
                                                       constant uint &history_len [[buffer(6)]],
                                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= channels) {
        return;
    }

    const uint history_capacity = kernel_dim - 1;
    float sum = 0.0f;
    for (uint kernel_index = 0; kernel_index < kernel_dim; ++kernel_index) {
        const uint lag = kernel_dim - 1 - kernel_index;
        float source = 0.0f;
        if (lag == 0) {
            source = current[gid];
        } else if (lag <= history_len) {
            const uint history_row = history_len - lag;
            source = history[history_row * channels + gid];
        } else {
            continue;
        }
        sum += source * weight[gid * kernel_dim + kernel_index];
    }
    output[gid] = sum / (1.0f + exp(-sum));

    if (history_capacity == 0) {
        return;
    }
    if (history_len < history_capacity) {
        history[history_len * channels + gid] = current[gid];
    } else {
        for (uint row = 0; row + 1 < history_capacity; ++row) {
            history[row * channels + gid] = history[(row + 1) * channels + gid];
        }
        history[(history_capacity - 1) * channels + gid] = current[gid];
    }
}

kernel void is_add_f32(device const float *left [[buffer(0)]],
                       device const float *right [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant uint &count [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }

    output[gid] = left[gid] + right[gid];
}

kernel void is_split_q_gate_f32(device const float *input [[buffer(0)]],
                                device float *q [[buffer(1)]],
                                device float *gate [[buffer(2)]],
                                constant uint &batch_size [[buffer(3)]],
                                constant uint &num_heads [[buffer(4)]],
                                constant uint &head_dim [[buffer(5)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint output_count = batch_size * num_heads * head_dim;
    if (gid >= output_count) {
        return;
    }

    const uint col = gid % head_dim;
    const uint head = (gid / head_dim) % num_heads;
    const uint batch = gid / (num_heads * head_dim);
    const uint input_base = batch * (num_heads * 2 * head_dim) + head * (2 * head_dim);
    q[gid] = input[input_base + col];
    gate[gid] = input[input_base + head_dim + col];
}

kernel void is_split_qkv_f32(device const float *input [[buffer(0)]],
                             device float *q [[buffer(1)]],
                             device float *k [[buffer(2)]],
                             device float *v [[buffer(3)]],
                             constant uint &seq_len [[buffer(4)]],
                             constant uint &num_key_heads [[buffer(5)]],
                             constant uint &num_value_heads [[buffer(6)]],
                             constant uint &key_head_dim [[buffer(7)]],
                             constant uint &value_head_dim [[buffer(8)]],
                             uint gid [[thread_position_in_grid]]) {
    const uint key_value_features = num_key_heads * key_head_dim;
    const uint value_features = num_value_heads * value_head_dim;
    const uint qkv_features = key_value_features * 2 + value_features;
    const uint input_count = seq_len * qkv_features;
    if (gid >= input_count) {
        return;
    }

    const uint token = gid / qkv_features;
    const uint col = gid - token * qkv_features;
    if (col < key_value_features) {
        q[token * key_value_features + col] = input[gid];
    } else if (col < key_value_features * 2) {
        k[token * key_value_features + col - key_value_features] = input[gid];
    } else {
        v[token * value_features + col - key_value_features * 2] = input[gid];
    }
}

static inline float is_softplus_f32(float value) {
    if (value > 20.0f) {
        return value;
    }
    if (value < -20.0f) {
        return exp(value);
    }
    return log(1.0f + exp(value));
}

kernel void is_gated_delta_f32(device const float *q [[buffer(0)]],
                               device const float *k [[buffer(1)]],
                               device const float *v [[buffer(2)]],
                               device const float *a [[buffer(3)]],
                               device const float *b [[buffer(4)]],
                               device const float *a_log [[buffer(5)]],
                               device const float *dt_bias [[buffer(6)]],
                               device float *output [[buffer(7)]],
                               constant uint &seq_len [[buffer(8)]],
                               constant uint &num_key_heads [[buffer(9)]],
                               constant uint &num_value_heads [[buffer(10)]],
                               constant uint &key_head_dim [[buffer(11)]],
                               constant uint &value_head_dim [[buffer(12)]],
                               uint gid [[thread_position_in_grid]]) {
    const uint output_lane_count = num_value_heads * value_head_dim;
    if (gid >= output_lane_count) {
        return;
    }

    const uint value_dim = gid % value_head_dim;
    const uint value_head = gid / value_head_dim;
    const uint repeat = num_value_heads / num_key_heads;
    const uint key_head = value_head / repeat;
    float state[256];
    for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
        state[key_dim] = 0.0f;
    }

    for (uint token = 0; token < seq_len; ++token) {
        const uint gate_index = token * num_value_heads + value_head;
        const float g =
            exp(-(exp(a_log[value_head]) * is_softplus_f32(a[gate_index] + dt_bias[value_head])));
        const float beta = 1.0f / (1.0f + exp(-b[gate_index]));

        for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
            state[key_dim] *= g;
        }

        float kv_mem = 0.0f;
        for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
            const uint k_index = (token * num_key_heads + key_head) * key_head_dim + key_dim;
            kv_mem += state[key_dim] * k[k_index];
        }

        const uint value_index =
            (token * num_value_heads + value_head) * value_head_dim + value_dim;
        const float delta = (v[value_index] - kv_mem) * beta;
        for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
            const uint k_index = (token * num_key_heads + key_head) * key_head_dim + key_dim;
            state[key_dim] += k[k_index] * delta;
        }

        float output_value = 0.0f;
        for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
            const uint q_index = (token * num_key_heads + key_head) * key_head_dim + key_dim;
            output_value += state[key_dim] * q[q_index];
        }
        output[value_index] = output_value;
    }
}

kernel void is_gated_delta_with_state_f32(device const float *q [[buffer(0)]],
                                          device const float *k [[buffer(1)]],
                                          device const float *v [[buffer(2)]],
                                          device const float *a [[buffer(3)]],
                                          device const float *b [[buffer(4)]],
                                          device const float *a_log [[buffer(5)]],
                                          device const float *dt_bias [[buffer(6)]],
                                          device float *state_output [[buffer(7)]],
                                          device float *output [[buffer(8)]],
                                          constant uint &seq_len [[buffer(9)]],
                                          constant uint &num_key_heads [[buffer(10)]],
                                          constant uint &num_value_heads [[buffer(11)]],
                                          constant uint &key_head_dim [[buffer(12)]],
                                          constant uint &value_head_dim [[buffer(13)]],
                                          uint gid [[thread_position_in_grid]]) {
    const uint output_lane_count = num_value_heads * value_head_dim;
    if (gid >= output_lane_count) {
        return;
    }

    const uint value_dim = gid % value_head_dim;
    const uint value_head = gid / value_head_dim;
    const uint repeat = num_value_heads / num_key_heads;
    const uint key_head = value_head / repeat;
    float state[256];
    for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
        state[key_dim] = 0.0f;
    }

    for (uint token = 0; token < seq_len; ++token) {
        const uint gate_index = token * num_value_heads + value_head;
        const float g =
            exp(-(exp(a_log[value_head]) * is_softplus_f32(a[gate_index] + dt_bias[value_head])));
        const float beta = 1.0f / (1.0f + exp(-b[gate_index]));

        for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
            state[key_dim] *= g;
        }

        float kv_mem = 0.0f;
        for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
            const uint k_index = (token * num_key_heads + key_head) * key_head_dim + key_dim;
            kv_mem += state[key_dim] * k[k_index];
        }

        const uint value_index =
            (token * num_value_heads + value_head) * value_head_dim + value_dim;
        const float delta = (v[value_index] - kv_mem) * beta;
        for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
            const uint k_index = (token * num_key_heads + key_head) * key_head_dim + key_dim;
            state[key_dim] += k[k_index] * delta;
        }

        float output_value = 0.0f;
        for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
            const uint q_index = (token * num_key_heads + key_head) * key_head_dim + key_dim;
            output_value += state[key_dim] * q[q_index];
        }
        output[value_index] = output_value;
    }

    for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
        const uint state_index = (value_head * value_head_dim + value_dim) * key_head_dim + key_dim;
        state_output[state_index] = state[key_dim];
    }
}

kernel void is_gated_delta_step_f32(device const float *q [[buffer(0)]],
                                    device const float *k [[buffer(1)]],
                                    device const float *v [[buffer(2)]],
                                    device const float *a [[buffer(3)]],
                                    device const float *b [[buffer(4)]],
                                    device const float *a_log [[buffer(5)]],
                                    device const float *dt_bias [[buffer(6)]],
                                    device float *state [[buffer(7)]],
                                    device float *output [[buffer(8)]],
                                    constant uint &num_key_heads [[buffer(9)]],
                                    constant uint &num_value_heads [[buffer(10)]],
                                    constant uint &key_head_dim [[buffer(11)]],
                                    constant uint &value_head_dim [[buffer(12)]],
                                    uint gid [[thread_position_in_grid]]) {
    const uint output_lane_count = num_value_heads * value_head_dim;
    if (gid >= output_lane_count) {
        return;
    }

    const uint value_dim = gid % value_head_dim;
    const uint value_head = gid / value_head_dim;
    const uint repeat = num_value_heads / num_key_heads;
    const uint key_head = value_head / repeat;
    const float g =
        exp(-(exp(a_log[value_head]) * is_softplus_f32(a[value_head] + dt_bias[value_head])));
    const float beta = 1.0f / (1.0f + exp(-b[value_head]));

    for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
        const uint state_index = (value_head * value_head_dim + value_dim) * key_head_dim + key_dim;
        state[state_index] *= g;
    }

    float kv_mem = 0.0f;
    for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
        const uint state_index = (value_head * value_head_dim + value_dim) * key_head_dim + key_dim;
        const uint k_index = key_head * key_head_dim + key_dim;
        kv_mem += state[state_index] * k[k_index];
    }

    const uint value_index = value_head * value_head_dim + value_dim;
    const float delta = (v[value_index] - kv_mem) * beta;
    for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
        const uint state_index = (value_head * value_head_dim + value_dim) * key_head_dim + key_dim;
        const uint k_index = key_head * key_head_dim + key_dim;
        state[state_index] += k[k_index] * delta;
    }

    float output_value = 0.0f;
    for (uint key_dim = 0; key_dim < key_head_dim; ++key_dim) {
        const uint state_index = (value_head * value_head_dim + value_dim) * key_head_dim + key_dim;
        const uint q_index = key_head * key_head_dim + key_dim;
        output_value += state[state_index] * q[q_index];
    }
    output[value_index] = output_value;
}

kernel void is_rope_f32(device const float *input [[buffer(0)]],
                        device float *output [[buffer(1)]],
                        constant uint &seq_len [[buffer(2)]],
                        constant uint &num_heads [[buffer(3)]],
                        constant uint &head_dim [[buffer(4)]],
                        constant uint &rotary_dim [[buffer(5)]],
                        constant float &theta [[buffer(6)]],
                        constant uint &position_offset [[buffer(7)]],
                        uint gid [[thread_position_in_grid]]) {
    const uint output_count = seq_len * num_heads * head_dim;
    if (gid >= output_count) {
        return;
    }

    const uint dim = gid % head_dim;
    if (dim >= rotary_dim) {
        output[gid] = input[gid];
        return;
    }

    const uint half_rotary = rotary_dim / 2;
    const uint pair = dim < half_rotary ? dim : dim - half_rotary;
    const uint token = gid / (num_heads * head_dim);
    const uint row_base = (gid / head_dim) * head_dim;
    const float inv_freq = pow(theta, -float(pair) / float(half_rotary));
    const float angle = float(position_offset + token) * inv_freq;
    const float c = cos(angle);
    const float s = sin(angle);
    const float x1 = input[row_base + pair];
    const float x2 = input[row_base + half_rotary + pair];

    if (dim < half_rotary) {
        output[gid] = x1 * c - x2 * s;
    } else {
        output[gid] = x1 * s + x2 * c;
    }
}

kernel void is_copy_f32(device const float *source [[buffer(0)]],
                        device float *destination [[buffer(1)]],
                        constant uint &source_element_offset [[buffer(2)]],
                        constant uint &destination_element_offset [[buffer(3)]],
                        constant uint &count [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }

    destination[destination_element_offset + gid] = source[source_element_offset + gid];
}

constant uint IS_ATTENTION_MAX_CACHED_SCORES = 4096;

kernel void is_causal_attention_f32_scalar(device const float *q [[buffer(0)]],
                                           device const float *k [[buffer(1)]],
                                           device const float *v [[buffer(2)]],
                                           device float *output [[buffer(3)]],
                                           constant uint &seq_len [[buffer(4)]],
                                           constant uint &num_heads [[buffer(5)]],
                                           constant uint &num_kv_heads [[buffer(6)]],
                                           constant uint &head_dim [[buffer(7)]],
                                           uint gid [[thread_position_in_grid]]) {
    const uint output_count = seq_len * num_heads * head_dim;
    if (gid >= output_count) {
        return;
    }

    const uint dim = gid % head_dim;
    const uint head = (gid / head_dim) % num_heads;
    const uint query_pos = gid / (num_heads * head_dim);
    const uint kv_head = head * num_kv_heads / num_heads;
    const uint q_base = (query_pos * num_heads + head) * head_dim;
    const float scale = rsqrt(float(head_dim));

    float max_score = -INFINITY;
    for (uint key_pos = 0; key_pos <= query_pos; ++key_pos) {
        const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        for (uint score_dim = 0; score_dim < head_dim; ++score_dim) {
            score += q[q_base + score_dim] * k[k_base + score_dim];
        }
        max_score = max(max_score, score * scale);
    }

    float denominator = 0.0f;
    for (uint key_pos = 0; key_pos <= query_pos; ++key_pos) {
        const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        for (uint score_dim = 0; score_dim < head_dim; ++score_dim) {
            score += q[q_base + score_dim] * k[k_base + score_dim];
        }
        denominator += exp((score * scale) - max_score);
    }

    float weighted_sum = 0.0f;
    for (uint key_pos = 0; key_pos <= query_pos; ++key_pos) {
        const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
        const uint v_base = (key_pos * num_kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        for (uint score_dim = 0; score_dim < head_dim; ++score_dim) {
            score += q[q_base + score_dim] * k[k_base + score_dim];
        }
        const float weight = exp((score * scale) - max_score) / denominator;
        weighted_sum += weight * v[v_base + dim];
    }
    output[gid] = weighted_sum;
}

kernel void is_decode_attention_f32_scalar(device const float *q [[buffer(0)]],
                                           device const float *k [[buffer(1)]],
                                           device const float *v [[buffer(2)]],
                                           device float *output [[buffer(3)]],
                                           constant uint &kv_len [[buffer(4)]],
                                           constant uint &num_heads [[buffer(5)]],
                                           constant uint &num_kv_heads [[buffer(6)]],
                                           constant uint &head_dim [[buffer(7)]],
                                           uint gid [[thread_position_in_grid]]) {
    const uint output_count = num_heads * head_dim;
    if (gid >= output_count) {
        return;
    }

    const uint dim = gid % head_dim;
    const uint head = gid / head_dim;
    const uint kv_head = head * num_kv_heads / num_heads;
    const uint q_base = head * head_dim;
    const float scale = rsqrt(float(head_dim));

    float max_score = -INFINITY;
    for (uint key_pos = 0; key_pos < kv_len; ++key_pos) {
        const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        for (uint score_dim = 0; score_dim < head_dim; ++score_dim) {
            score += q[q_base + score_dim] * k[k_base + score_dim];
        }
        max_score = max(max_score, score * scale);
    }

    float denominator = 0.0f;
    for (uint key_pos = 0; key_pos < kv_len; ++key_pos) {
        const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        for (uint score_dim = 0; score_dim < head_dim; ++score_dim) {
            score += q[q_base + score_dim] * k[k_base + score_dim];
        }
        denominator += exp((score * scale) - max_score);
    }

    float weighted_sum = 0.0f;
    for (uint key_pos = 0; key_pos < kv_len; ++key_pos) {
        const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
        const uint v_base = (key_pos * num_kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        for (uint score_dim = 0; score_dim < head_dim; ++score_dim) {
            score += q[q_base + score_dim] * k[k_base + score_dim];
        }
        const float weight = exp((score * scale) - max_score) / denominator;
        weighted_sum += weight * v[v_base + dim];
    }
    output[gid] = weighted_sum;
}

kernel void is_causal_attention_f32(device const float *q [[buffer(0)]],
                                    device const float *k [[buffer(1)]],
                                    device const float *v [[buffer(2)]],
                                    device float *output [[buffer(3)]],
                                    constant uint &seq_len [[buffer(4)]],
                                    constant uint &num_heads [[buffer(5)]],
                                    constant uint &num_kv_heads [[buffer(6)]],
                                    constant uint &head_dim [[buffer(7)]],
                                    uint query_head [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint threads [[threads_per_threadgroup]]) {
    const uint group_count = seq_len * num_heads;
    if (query_head >= group_count || seq_len > IS_ATTENTION_MAX_CACHED_SCORES) {
        return;
    }

    threadgroup float scores[IS_ATTENTION_MAX_CACHED_SCORES];
    threadgroup float partial_sums[256];
    const uint head = query_head % num_heads;
    const uint query_pos = query_head / num_heads;
    const uint kv_head = head * num_kv_heads / num_heads;
    const uint q_base = (query_pos * num_heads + head) * head_dim;
    const float scale = rsqrt(float(head_dim));

    float local_max = -INFINITY;
    for (uint key_pos = tid; key_pos <= query_pos; key_pos += threads) {
        const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        for (uint score_dim = 0; score_dim < head_dim; ++score_dim) {
            score += q[q_base + score_dim] * k[k_base + score_dim];
        }
        const float scaled_score = score * scale;
        scores[key_pos] = scaled_score;
        local_max = max(local_max, scaled_score);
    }

    partial_sums[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial_sums[tid] = max(partial_sums[tid], partial_sums[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float max_score = partial_sums[0];
    float local_denominator = 0.0f;
    for (uint key_pos = tid; key_pos <= query_pos; key_pos += threads) {
        const float weight = exp(scores[key_pos] - max_score);
        scores[key_pos] = weight;
        local_denominator += weight;
    }

    partial_sums[tid] = local_denominator;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial_sums[tid] += partial_sums[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float denominator = partial_sums[0];
    for (uint dim = tid; dim < head_dim; dim += threads) {
        float weighted_sum = 0.0f;
        for (uint key_pos = 0; key_pos <= query_pos; ++key_pos) {
            const uint v_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            weighted_sum += (scores[key_pos] / denominator) * v[v_base + dim];
        }
        output[q_base + dim] = weighted_sum;
    }
}

kernel void is_decode_attention_f32(device const float *q [[buffer(0)]],
                                    device const float *k [[buffer(1)]],
                                    device const float *v [[buffer(2)]],
                                    device float *output [[buffer(3)]],
                                    constant uint &kv_len [[buffer(4)]],
                                    constant uint &num_heads [[buffer(5)]],
                                    constant uint &num_kv_heads [[buffer(6)]],
                                    constant uint &head_dim [[buffer(7)]],
                                    uint head [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint threads [[threads_per_threadgroup]]) {
    if (head >= num_heads || kv_len > IS_ATTENTION_MAX_CACHED_SCORES) {
        return;
    }

    threadgroup float scores[IS_ATTENTION_MAX_CACHED_SCORES];
    threadgroup float partial_sums[256];
    const uint kv_head = head * num_kv_heads / num_heads;
    const uint q_base = head * head_dim;
    const float scale = rsqrt(float(head_dim));

    float local_max = -INFINITY;
    for (uint key_pos = tid; key_pos < kv_len; key_pos += threads) {
        const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        for (uint score_dim = 0; score_dim < head_dim; ++score_dim) {
            score += q[q_base + score_dim] * k[k_base + score_dim];
        }
        const float scaled_score = score * scale;
        scores[key_pos] = scaled_score;
        local_max = max(local_max, scaled_score);
    }

    partial_sums[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial_sums[tid] = max(partial_sums[tid], partial_sums[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float max_score = partial_sums[0];
    float local_denominator = 0.0f;
    for (uint key_pos = tid; key_pos < kv_len; key_pos += threads) {
        const float weight = exp(scores[key_pos] - max_score);
        scores[key_pos] = weight;
        local_denominator += weight;
    }

    partial_sums[tid] = local_denominator;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial_sums[tid] += partial_sums[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float denominator = partial_sums[0];
    for (uint dim = tid; dim < head_dim; dim += threads) {
        float weighted_sum = 0.0f;
        for (uint key_pos = 0; key_pos < kv_len; ++key_pos) {
            const uint v_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            weighted_sum += (scores[key_pos] / denominator) * v[v_base + dim];
        }
        output[q_base + dim] = weighted_sum;
    }
}

kernel void is_rms_norm_f32(device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant uint &rows [[buffer(3)]],
                            constant uint &hidden [[buffer(4)]],
                            constant float &epsilon [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]]) {
    if (row >= rows) {
        return;
    }

    threadgroup float partial_sums[256];
    const uint base = row * hidden;
    float sum_squares = 0.0f;
    for (uint col = tid; col < hidden; col += threads) {
        const float value = input[base + col];
        sum_squares += value * value;
    }

    partial_sums[tid] = sum_squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial_sums[tid] += partial_sums[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float scale = rsqrt((partial_sums[0] / float(hidden)) + epsilon);
    for (uint col = tid; col < hidden; col += threads) {
        output[base + col] = input[base + col] * scale * weight[col];
    }
}

kernel void is_linear_f32(device const float *input [[buffer(0)]],
                          device const float *weight [[buffer(1)]],
                          device const float *bias [[buffer(2)]],
                          device float *output [[buffer(3)]],
                          constant uint &batch_size [[buffer(4)]],
                          constant uint &in_features [[buffer(5)]],
                          constant uint &out_features [[buffer(6)]],
                          constant uint &has_bias [[buffer(7)]],
                          uint gid [[thread_position_in_grid]]) {
    const uint output_count = batch_size * out_features;
    if (gid >= output_count) {
        return;
    }

    const uint row = gid / out_features;
    const uint out_col = gid - (row * out_features);
    float sum = has_bias != 0 ? bias[out_col] : 0.0f;
    for (uint in_col = 0; in_col < in_features; ++in_col) {
        sum += input[row * in_features + in_col] * weight[out_col * in_features + in_col];
    }
    output[gid] = sum;
}

kernel void is_linear_q4_f32(device const float *input [[buffer(0)]],
                             device const uchar *qweight [[buffer(1)]],
                             device const float *qscales [[buffer(2)]],
                             device const float *qbiases [[buffer(3)]],
                             device const float *bias [[buffer(4)]],
                             device float *output [[buffer(5)]],
                             constant uint &batch_size [[buffer(6)]],
                             constant uint &in_features [[buffer(7)]],
                             constant uint &out_features [[buffer(8)]],
                             constant uint &group_size [[buffer(9)]],
                             constant uint &groups_per_row [[buffer(10)]],
                             constant uint &has_bias [[buffer(11)]],
                             uint gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint threads [[threads_per_threadgroup]]) {
    const uint out_tile = 4;
    const uint out_tile_count = (out_features + out_tile - 1) / out_tile;
    const uint group_count = batch_size * out_tile_count;
    if (gid >= group_count) {
        return;
    }

    threadgroup float partial_sums0[256];
    threadgroup float partial_sums1[256];
    threadgroup float partial_sums2[256];
    threadgroup float partial_sums3[256];
    const uint row = gid / out_tile_count;
    const uint first_out_col = (gid - (row * out_tile_count)) * out_tile;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    for (uint in_col = tid; in_col < in_features; in_col += threads) {
        const float input_value = input[row * in_features + in_col];
        const uint group_offset = in_col / group_size;

        const uint out_col0 = first_out_col;
        if (out_col0 < out_features) {
            const uint weight_index = out_col0 * in_features + in_col;
            const uchar packed = qweight[weight_index >> 1];
            const uint code =
                (weight_index & 1) == 0 ? (uint)(packed & 0x0f) : (uint)(packed >> 4);
            const uint group = out_col0 * groups_per_row + group_offset;
            sum0 += input_value * (float(code) * qscales[group] + qbiases[group]);
        }

        const uint out_col1 = first_out_col + 1;
        if (out_col1 < out_features) {
            const uint weight_index = out_col1 * in_features + in_col;
            const uchar packed = qweight[weight_index >> 1];
            const uint code =
                (weight_index & 1) == 0 ? (uint)(packed & 0x0f) : (uint)(packed >> 4);
            const uint group = out_col1 * groups_per_row + group_offset;
            sum1 += input_value * (float(code) * qscales[group] + qbiases[group]);
        }

        const uint out_col2 = first_out_col + 2;
        if (out_col2 < out_features) {
            const uint weight_index = out_col2 * in_features + in_col;
            const uchar packed = qweight[weight_index >> 1];
            const uint code =
                (weight_index & 1) == 0 ? (uint)(packed & 0x0f) : (uint)(packed >> 4);
            const uint group = out_col2 * groups_per_row + group_offset;
            sum2 += input_value * (float(code) * qscales[group] + qbiases[group]);
        }

        const uint out_col3 = first_out_col + 3;
        if (out_col3 < out_features) {
            const uint weight_index = out_col3 * in_features + in_col;
            const uchar packed = qweight[weight_index >> 1];
            const uint code =
                (weight_index & 1) == 0 ? (uint)(packed & 0x0f) : (uint)(packed >> 4);
            const uint group = out_col3 * groups_per_row + group_offset;
            sum3 += input_value * (float(code) * qscales[group] + qbiases[group]);
        }
    }

    partial_sums0[tid] = sum0;
    partial_sums1[tid] = sum1;
    partial_sums2[tid] = sum2;
    partial_sums3[tid] = sum3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = threads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial_sums0[tid] += partial_sums0[tid + stride];
            partial_sums1[tid] += partial_sums1[tid + stride];
            partial_sums2[tid] += partial_sums2[tid + stride];
            partial_sums3[tid] += partial_sums3[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        const uint output_base = row * out_features + first_out_col;
        if (first_out_col < out_features) {
            output[output_base] =
                partial_sums0[0] + (has_bias != 0 ? bias[first_out_col] : 0.0f);
        }
        if (first_out_col + 1 < out_features) {
            output[output_base + 1] =
                partial_sums1[0] + (has_bias != 0 ? bias[first_out_col + 1] : 0.0f);
        }
        if (first_out_col + 2 < out_features) {
            output[output_base + 2] =
                partial_sums2[0] + (has_bias != 0 ? bias[first_out_col + 2] : 0.0f);
        }
        if (first_out_col + 3 < out_features) {
            output[output_base + 3] =
                partial_sums3[0] + (has_bias != 0 ? bias[first_out_col + 3] : 0.0f);
        }
    }
}

kernel void is_embedding_q4_f32(device const uint *token_ids [[buffer(0)]],
                                device const uchar *qweight [[buffer(1)]],
                                device const float *qscales [[buffer(2)]],
                                device const float *qbiases [[buffer(3)]],
                                device float *output [[buffer(4)]],
                                constant uint &token_count [[buffer(5)]],
                                constant uint &vocab_size [[buffer(6)]],
                                constant uint &hidden_size [[buffer(7)]],
                                constant uint &group_size [[buffer(8)]],
                                constant uint &groups_per_row [[buffer(9)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint output_count = token_count * hidden_size;
    if (gid >= output_count) {
        return;
    }

    const uint token_pos = gid / hidden_size;
    const uint hidden_col = gid - token_pos * hidden_size;
    const uint token_id = token_ids[token_pos];
    if (token_id >= vocab_size) {
        output[gid] = 0.0f;
        return;
    }

    const uint weight_index = token_id * hidden_size + hidden_col;
    const uchar packed = qweight[weight_index >> 1];
    const uint code = (weight_index & 1) == 0 ? (uint)(packed & 0x0f) : (uint)(packed >> 4);
    const uint group = token_id * groups_per_row + hidden_col / group_size;
    output[gid] = float(code) * qscales[group] + qbiases[group];
}
