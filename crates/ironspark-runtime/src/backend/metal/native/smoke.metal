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

kernel void is_f32_to_f16(device const float *input [[buffer(0)]],
                          device half *output [[buffer(1)]],
                          constant uint &count [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }
    output[gid] = half(input[gid]);
}

kernel void is_f32_to_f16_head_major(device const float *input [[buffer(0)]],
                                     device half *output [[buffer(1)]],
                                     constant uint &seq_len [[buffer(2)]],
                                     constant uint &num_heads [[buffer(3)]],
                                     constant uint &head_dim [[buffer(4)]],
                                     uint gid [[thread_position_in_grid]]) {
    const uint count = seq_len * num_heads * head_dim;
    if (gid >= count) {
        return;
    }

    const uint dim = gid % head_dim;
    const uint row = gid / head_dim;
    const uint head = row % num_heads;
    const uint token = row / num_heads;
    const uint output_index = (head * seq_len + token) * head_dim + dim;
    output[output_index] = half(input[gid]);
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

kernel void is_silu_mul_split_f32(device const float *input [[buffer(0)]],
                                  device float *output [[buffer(1)]],
                                  constant uint &batch_size [[buffer(2)]],
                                  constant uint &features [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]]) {
    const uint count = batch_size * features;
    if (gid >= count) {
        return;
    }

    const uint row = gid / features;
    const uint col = gid - row * features;
    const uint input_base = row * (features * 2);
    const float gate = input[input_base + col];
    const float up = input[input_base + features + col];
    output[gid] = (gate / (1.0f + exp(-gate))) * up;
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

kernel void is_split_full_attention_qkv_f32(device const float *input [[buffer(0)]],
                                            device float *q [[buffer(1)]],
                                            device float *k [[buffer(2)]],
                                            device float *v [[buffer(3)]],
                                            constant uint &seq_len [[buffer(4)]],
                                            constant uint &q_features [[buffer(5)]],
                                            constant uint &k_features [[buffer(6)]],
                                            constant uint &v_features [[buffer(7)]],
                                            uint gid [[thread_position_in_grid]]) {
    const uint output_features = q_features + k_features + v_features;
    const uint output_count = seq_len * output_features;
    if (gid >= output_count) {
        return;
    }

    const uint token = gid / output_features;
    const uint col = gid - token * output_features;
    if (col < q_features) {
        q[token * q_features + col] = input[gid];
    } else if (col < q_features + k_features) {
        k[token * k_features + col - q_features] = input[gid];
    } else {
        v[token * v_features + col - q_features - k_features] = input[gid];
    }
}

kernel void is_split_linear_attention_projections_f32(device const float *input [[buffer(0)]],
                                                      device float *qkv [[buffer(1)]],
                                                      device float *z [[buffer(2)]],
                                                      device float *a [[buffer(3)]],
                                                      device float *b [[buffer(4)]],
                                                      constant uint &seq_len [[buffer(5)]],
                                                      constant uint &qkv_features [[buffer(6)]],
                                                      constant uint &z_features [[buffer(7)]],
                                                      constant uint &a_features [[buffer(8)]],
                                                      constant uint &b_features [[buffer(9)]],
                                                      uint gid [[thread_position_in_grid]]) {
    const uint output_features = qkv_features + z_features + a_features + b_features;
    const uint output_count = seq_len * output_features;
    if (gid >= output_count) {
        return;
    }

    const uint token = gid / output_features;
    const uint col = gid - token * output_features;
    if (col < qkv_features) {
        qkv[token * qkv_features + col] = input[gid];
    } else if (col < qkv_features + z_features) {
        z[token * z_features + col - qkv_features] = input[gid];
    } else if (col < qkv_features + z_features + a_features) {
        a[token * a_features + col - qkv_features - z_features] = input[gid];
    } else {
        b[token * b_features + col - qkv_features - z_features - a_features] = input[gid];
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

kernel void is_gated_delta_params_f32(device const float *a [[buffer(0)]],
                                      device const float *b [[buffer(1)]],
                                      device const float *a_log [[buffer(2)]],
                                      device const float *dt_bias [[buffer(3)]],
                                      device float *decay [[buffer(4)]],
                                      device float *beta [[buffer(5)]],
                                      constant uint &seq_len [[buffer(6)]],
                                      constant uint &num_value_heads [[buffer(7)]],
                                      uint gid [[thread_position_in_grid]]) {
    const uint gate_count = seq_len * num_value_heads;
    if (gid >= gate_count) {
        return;
    }

    const uint value_head = gid % num_value_heads;
    decay[gid] =
        exp(-(exp(a_log[value_head]) * is_softplus_f32(a[gid] + dt_bias[value_head])));
    beta[gid] = 1.0f / (1.0f + exp(-b[gid]));
}

kernel void is_gated_delta_with_state_precomputed_f32(device const float *q [[buffer(0)]],
                                                      device const float *k [[buffer(1)]],
                                                      device const float *v [[buffer(2)]],
                                                      device const float *decay [[buffer(3)]],
                                                      device const float *beta [[buffer(4)]],
                                                      device float *state_output [[buffer(5)]],
                                                      device float *output [[buffer(6)]],
                                                      constant uint &seq_len [[buffer(7)]],
                                                      constant uint &num_key_heads [[buffer(8)]],
                                                      constant uint &num_value_heads [[buffer(9)]],
                                                      constant uint &key_head_dim [[buffer(10)]],
                                                      constant uint &value_head_dim [[buffer(11)]],
                                                      uint lane_gid [[threadgroup_position_in_grid]],
                                                      uint key_dim [[thread_position_in_threadgroup]]) {
    const uint output_lane_count = num_value_heads * value_head_dim;
    if (lane_gid >= output_lane_count || key_dim >= key_head_dim) {
        return;
    }

    threadgroup float partial[256];
    threadgroup float delta_shared;
    const uint value_dim = lane_gid % value_head_dim;
    const uint value_head = lane_gid / value_head_dim;
    const uint repeat = num_value_heads / num_key_heads;
    const uint key_head = value_head / repeat;
    float state_value = 0.0f;

    for (uint token = 0; token < seq_len; ++token) {
        const uint gate_index = token * num_value_heads + value_head;
        const float g = decay[gate_index];
        const float beta_value = beta[gate_index];
        const uint k_index = (token * num_key_heads + key_head) * key_head_dim + key_dim;
        state_value *= g;
        partial[key_dim] = state_value * k[k_index];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (key_dim < stride && key_dim + stride < key_head_dim) {
                partial[key_dim] += partial[key_dim + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint value_index =
            (token * num_value_heads + value_head) * value_head_dim + value_dim;
        if (key_dim == 0) {
            delta_shared = (v[value_index] - partial[0]) * beta_value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        state_value += k[k_index] * delta_shared;
        const uint q_index = (token * num_key_heads + key_head) * key_head_dim + key_dim;
        partial[key_dim] = state_value * q[q_index];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (key_dim < stride && key_dim + stride < key_head_dim) {
                partial[key_dim] += partial[key_dim + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (key_dim == 0) {
            output[value_index] = partial[0];
        }
    }

    const uint state_index = (value_head * value_head_dim + value_dim) * key_head_dim + key_dim;
    state_output[state_index] = state_value;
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

kernel void is_qk_rms_norm_rope_f32(device const float *q_input [[buffer(0)]],
                                    device const float *k_input [[buffer(1)]],
                                    device const float *q_weight [[buffer(2)]],
                                    device const float *k_weight [[buffer(3)]],
                                    device float *q_output [[buffer(4)]],
                                    device float *k_output [[buffer(5)]],
                                    constant uint &seq_len [[buffer(6)]],
                                    constant uint &num_attention_heads [[buffer(7)]],
                                    constant uint &num_key_value_heads [[buffer(8)]],
                                    constant uint &head_dim [[buffer(9)]],
                                    constant uint &rotary_dim [[buffer(10)]],
                                    constant float &theta [[buffer(11)]],
                                    constant float &epsilon [[buffer(12)]],
                                    constant uint &position_offset [[buffer(13)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint threads [[threads_per_threadgroup]]) {
    const uint q_rows = seq_len * num_attention_heads;
    const uint k_rows = seq_len * num_key_value_heads;
    if (row >= q_rows + k_rows) {
        return;
    }

    const bool is_q = row < q_rows;
    const uint local_row = is_q ? row : row - q_rows;
    const uint heads = is_q ? num_attention_heads : num_key_value_heads;
    device const float *input = is_q ? q_input : k_input;
    device const float *weight = is_q ? q_weight : k_weight;
    device float *output = is_q ? q_output : k_output;

    threadgroup float partial_sums[256];
    const uint base = local_row * head_dim;
    float sum_squares = 0.0f;
    for (uint col = tid; col < head_dim; col += threads) {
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

    const float scale = rsqrt((partial_sums[0] / float(head_dim)) + epsilon);
    const uint half_rotary = rotary_dim / 2;
    const uint token = local_row / heads;
    for (uint dim = tid; dim < head_dim; dim += threads) {
        if (dim >= rotary_dim) {
            output[base + dim] = input[base + dim] * scale * weight[dim];
            continue;
        }

        const uint pair = dim < half_rotary ? dim : dim - half_rotary;
        const float inv_freq = pow(theta, -float(pair) / float(half_rotary));
        const float angle = float(position_offset + token) * inv_freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const float x1 = input[base + pair] * scale * weight[pair];
        const float x2 = input[base + half_rotary + pair] * scale * weight[half_rotary + pair];

        if (dim < half_rotary) {
            output[base + dim] = x1 * c - x2 * s;
        } else {
            output[base + dim] = x1 * s + x2 * c;
        }
    }
}

constant bool is_qk_f16_head_major [[function_constant(701)]];

kernel void is_qk_rms_norm_rope_f32_f16(device const float *q_input [[buffer(0)]],
                                        device const float *k_input [[buffer(1)]],
                                        device const float *q_weight [[buffer(2)]],
                                        device const float *k_weight [[buffer(3)]],
                                        device float *q_output [[buffer(4)]],
                                        device float *k_output [[buffer(5)]],
                                        device half *q_output_f16 [[buffer(6)]],
                                        device half *k_output_f16 [[buffer(7)]],
                                        constant uint &seq_len [[buffer(8)]],
                                        constant uint &num_attention_heads [[buffer(9)]],
                                        constant uint &num_key_value_heads [[buffer(10)]],
                                        constant uint &head_dim [[buffer(11)]],
                                        constant uint &rotary_dim [[buffer(12)]],
                                        constant float &theta [[buffer(13)]],
                                        constant float &epsilon [[buffer(14)]],
                                        constant uint &position_offset [[buffer(15)]],
                                        uint row [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint threads [[threads_per_threadgroup]]) {
    const uint q_rows = seq_len * num_attention_heads;
    const uint k_rows = seq_len * num_key_value_heads;
    if (row >= q_rows + k_rows) {
        return;
    }

    const bool is_q = row < q_rows;
    const uint local_row = is_q ? row : row - q_rows;
    const uint heads = is_q ? num_attention_heads : num_key_value_heads;
    device const float *input = is_q ? q_input : k_input;
    device const float *weight = is_q ? q_weight : k_weight;
    device float *output = is_q ? q_output : k_output;
    device half *output_f16 = is_q ? q_output_f16 : k_output_f16;

    threadgroup float partial_sums[256];
    const uint base = local_row * head_dim;
    float sum_squares = 0.0f;
    for (uint col = tid; col < head_dim; col += threads) {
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

    const float scale = rsqrt((partial_sums[0] / float(head_dim)) + epsilon);
    const uint half_rotary = rotary_dim / 2;
    const uint token = local_row / heads;
    for (uint dim = tid; dim < head_dim; dim += threads) {
        float value = 0.0f;
        if (dim >= rotary_dim) {
            value = input[base + dim] * scale * weight[dim];
        } else {
            const uint pair = dim < half_rotary ? dim : dim - half_rotary;
            const float inv_freq = pow(theta, -float(pair) / float(half_rotary));
            const float angle = float(position_offset + token) * inv_freq;
            const float c = cos(angle);
            const float s = sin(angle);
            const float x1 = input[base + pair] * scale * weight[pair];
            const float x2 =
                input[base + half_rotary + pair] * scale * weight[half_rotary + pair];
            value = dim < half_rotary ? x1 * c - x2 * s : x1 * s + x2 * c;
        }
        output[base + dim] = value;
        const uint output_f16_base = is_qk_f16_head_major
            ? ((local_row % heads) * seq_len + token) * head_dim
            : base;
        output_f16[output_f16_base + dim] = half(value);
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
constant uint IS_ATTENTION_MAX_THREADS = 512;
constant uint IS_CAUSAL_ATTENTION_SCORE_DIM_THREADS = 32;
constant uint IS_CAUSAL_ATTENTION_Q_TILE = 4;
constant uint IS_CAUSAL_ATTENTION_K_TILE = 16;
constant uint IS_CAUSAL_ATTENTION_QTILE_SCORE_DIM_THREADS = 8;
constant uint IS_CAUSAL_ATTENTION_MAX_HEAD_DIM = 256;
constant uint IS_DECODE_ATTENTION_TILE_SIZE = 1024;
constant uint IS_DECODE_ATTENTION_MAX_HEAD_DIM = 256;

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
    threadgroup float partial_sums[IS_ATTENTION_MAX_THREADS];
    threadgroup float weighted_partials[IS_ATTENTION_MAX_THREADS];
    const uint head = query_head % num_heads;
    const uint query_pos = query_head / num_heads;
    const uint kv_head = head * num_kv_heads / num_heads;
    const uint q_base = (query_pos * num_heads + head) * head_dim;
    const float scale = rsqrt(float(head_dim));
    const uint score_key_lanes = max(1u, threads / IS_CAUSAL_ATTENTION_SCORE_DIM_THREADS);
    const uint score_key_lane = tid / IS_CAUSAL_ATTENTION_SCORE_DIM_THREADS;
    const uint score_dim_lane = tid % IS_CAUSAL_ATTENTION_SCORE_DIM_THREADS;

    float local_max = -INFINITY;
    for (uint tile_start = 0; tile_start <= query_pos; tile_start += score_key_lanes) {
        const uint remaining = query_pos + 1 - tile_start;
        const uint tile_len = min(score_key_lanes, remaining);
        float partial_score = 0.0f;
        if (score_key_lane < tile_len) {
            const uint key_pos = tile_start + score_key_lane;
            const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            for (uint score_dim = score_dim_lane; score_dim < head_dim;
                 score_dim += IS_CAUSAL_ATTENTION_SCORE_DIM_THREADS) {
                partial_score += q[q_base + score_dim] * k[k_base + score_dim];
            }
        }
        partial_sums[tid] = partial_score;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = IS_CAUSAL_ATTENTION_SCORE_DIM_THREADS >> 1; stride > 0; stride >>= 1) {
            if (score_key_lane < tile_len && score_dim_lane < stride) {
                partial_sums[tid] += partial_sums[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (score_key_lane < tile_len && score_dim_lane == 0) {
            const uint key_pos = tile_start + score_key_lane;
            const float scaled_score = partial_sums[tid] * scale;
            scores[key_pos] = scaled_score;
            local_max = max(local_max, scaled_score);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    const uint value_segments = max(1u, threads / head_dim);
    const uint value_dim = tid % head_dim;
    const uint value_segment = tid / head_dim;
    if (value_segment < value_segments) {
        float weighted_sum = 0.0f;
        for (uint key_pos = value_segment; key_pos <= query_pos; key_pos += value_segments) {
            const uint v_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            weighted_sum += (scores[key_pos] / denominator) * v[v_base + value_dim];
        }
        weighted_partials[tid] = weighted_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint dim = tid; dim < head_dim; dim += threads) {
        float weighted_sum = 0.0f;
        for (uint segment = 0; segment < value_segments; ++segment) {
            weighted_sum += weighted_partials[segment * head_dim + dim];
        }
        output[q_base + dim] = weighted_sum;
    }
}

kernel void is_causal_attention_f32_qtile4(device const float *q [[buffer(0)]],
                                           device const float *k [[buffer(1)]],
                                           device const float *v [[buffer(2)]],
                                           device float *output [[buffer(3)]],
                                           constant uint &seq_len [[buffer(4)]],
                                           constant uint &num_heads [[buffer(5)]],
                                           constant uint &num_kv_heads [[buffer(6)]],
                                           constant uint &head_dim [[buffer(7)]],
                                           uint query_block_head [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint threads [[threads_per_threadgroup]]) {
    const uint query_blocks = (seq_len + IS_CAUSAL_ATTENTION_Q_TILE - 1) /
                              IS_CAUSAL_ATTENTION_Q_TILE;
    const uint group_count = query_blocks * num_heads;
    if (query_block_head >= group_count || seq_len > IS_ATTENTION_MAX_CACHED_SCORES ||
        head_dim > IS_CAUSAL_ATTENTION_MAX_HEAD_DIM ||
        threads < IS_ATTENTION_MAX_THREADS) {
        return;
    }

    threadgroup float score_partials[IS_ATTENTION_MAX_THREADS];
    threadgroup float scores[IS_CAUSAL_ATTENTION_Q_TILE * IS_CAUSAL_ATTENTION_K_TILE];
    threadgroup float output_acc[IS_CAUSAL_ATTENTION_Q_TILE * IS_CAUSAL_ATTENTION_MAX_HEAD_DIM];
    threadgroup float row_max[IS_CAUSAL_ATTENTION_Q_TILE];
    threadgroup float row_denominator[IS_CAUSAL_ATTENTION_Q_TILE];
    threadgroup float tile_max[IS_CAUSAL_ATTENTION_Q_TILE];
    threadgroup float tile_denominator[IS_CAUSAL_ATTENTION_Q_TILE];
    threadgroup float previous_scale[IS_CAUSAL_ATTENTION_Q_TILE];
    threadgroup float tile_scale[IS_CAUSAL_ATTENTION_Q_TILE];

    const uint head = query_block_head % num_heads;
    const uint query_block = query_block_head / num_heads;
    const uint query_start = query_block * IS_CAUSAL_ATTENTION_Q_TILE;
    const uint valid_queries = min(IS_CAUSAL_ATTENTION_Q_TILE, seq_len - query_start);
    const uint max_query_pos = query_start + valid_queries - 1;
    const uint kv_head = head * num_kv_heads / num_heads;
    const float scale = rsqrt(float(head_dim));

    for (uint index = tid; index < valid_queries * head_dim; index += threads) {
        output_acc[index] = 0.0f;
    }
    if (tid < IS_CAUSAL_ATTENTION_Q_TILE) {
        row_max[tid] = -INFINITY;
        row_denominator[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint score_dim_lane = tid % IS_CAUSAL_ATTENTION_QTILE_SCORE_DIM_THREADS;
    const uint score_index = tid / IS_CAUSAL_ATTENTION_QTILE_SCORE_DIM_THREADS;
    const uint score_key_lane = score_index % IS_CAUSAL_ATTENTION_K_TILE;
    const uint score_query_lane = score_index / IS_CAUSAL_ATTENTION_K_TILE;

    for (uint tile_start = 0; tile_start <= max_query_pos;
         tile_start += IS_CAUSAL_ATTENTION_K_TILE) {
        const uint remaining = seq_len - tile_start;
        const uint tile_len = min(IS_CAUSAL_ATTENTION_K_TILE, remaining);
        const uint query_pos = query_start + score_query_lane;
        const uint key_pos = tile_start + score_key_lane;
        const bool active_score = score_query_lane < valid_queries &&
                                  score_key_lane < tile_len &&
                                  key_pos <= query_pos;
        float partial_score = 0.0f;
        if (active_score) {
            const uint q_base = (query_pos * num_heads + head) * head_dim;
            const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            for (uint dim = score_dim_lane; dim < head_dim;
                 dim += IS_CAUSAL_ATTENTION_QTILE_SCORE_DIM_THREADS) {
                partial_score += q[q_base + dim] * k[k_base + dim];
            }
        }
        score_partials[tid] = partial_score;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = IS_CAUSAL_ATTENTION_QTILE_SCORE_DIM_THREADS >> 1; stride > 0;
             stride >>= 1) {
            if (active_score && score_dim_lane < stride) {
                score_partials[tid] += score_partials[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (score_query_lane < IS_CAUSAL_ATTENTION_Q_TILE &&
            score_key_lane < IS_CAUSAL_ATTENTION_K_TILE && score_dim_lane == 0) {
            const uint packed_score_index = score_query_lane * IS_CAUSAL_ATTENTION_K_TILE +
                                            score_key_lane;
            scores[packed_score_index] = active_score ? score_partials[tid] * scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < IS_CAUSAL_ATTENTION_Q_TILE) {
            float local_tile_max = -INFINITY;
            if (tid < valid_queries) {
                const uint score_base = tid * IS_CAUSAL_ATTENTION_K_TILE;
                for (uint key_lane = 0; key_lane < tile_len; ++key_lane) {
                    local_tile_max = max(local_tile_max, scores[score_base + key_lane]);
                }
            }
            tile_max[tid] = local_tile_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < IS_CAUSAL_ATTENTION_Q_TILE) {
            float local_tile_denominator = 0.0f;
            if (tid < valid_queries && tile_max[tid] != -INFINITY) {
                const uint score_base = tid * IS_CAUSAL_ATTENTION_K_TILE;
                for (uint key_lane = 0; key_lane < tile_len; ++key_lane) {
                    const float score = scores[score_base + key_lane];
                    const float weight = score == -INFINITY ? 0.0f : exp(score - tile_max[tid]);
                    scores[score_base + key_lane] = weight;
                    local_tile_denominator += weight;
                }
            }
            tile_denominator[tid] = local_tile_denominator;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < IS_CAUSAL_ATTENTION_Q_TILE) {
            const float previous_max = row_max[tid];
            const float previous_denominator = row_denominator[tid];
            const float next_max = max(previous_max, tile_max[tid]);
            previous_scale[tid] = previous_denominator == 0.0f ? 0.0f
                                                               : exp(previous_max - next_max);
            tile_scale[tid] = tile_denominator[tid] == 0.0f ? 0.0f
                                                            : exp(tile_max[tid] - next_max);
            row_max[tid] = next_max;
            row_denominator[tid] = previous_denominator * previous_scale[tid] +
                                   tile_denominator[tid] * tile_scale[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint index = tid; index < valid_queries * head_dim; index += threads) {
            const uint query_lane = index / head_dim;
            const uint dim = index - query_lane * head_dim;
            const uint query_pos_for_lane = query_start + query_lane;
            float tile_weighted_sum = 0.0f;
            const uint score_base = query_lane * IS_CAUSAL_ATTENTION_K_TILE;
            for (uint key_lane = 0; key_lane < tile_len; ++key_lane) {
                const uint key_pos_for_lane = tile_start + key_lane;
                if (key_pos_for_lane <= query_pos_for_lane) {
                    const uint v_base = (key_pos_for_lane * num_kv_heads + kv_head) * head_dim;
                    tile_weighted_sum += scores[score_base + key_lane] * v[v_base + dim];
                }
            }
            output_acc[index] = output_acc[index] * previous_scale[query_lane] +
                                tile_weighted_sum * tile_scale[query_lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint index = tid; index < valid_queries * head_dim; index += threads) {
        const uint query_lane = index / head_dim;
        const uint dim = index - query_lane * head_dim;
        const uint query_pos = query_start + query_lane;
        const uint output_base = (query_pos * num_heads + head) * head_dim;
        output[output_base + dim] = output_acc[index] / row_denominator[query_lane];
    }
}

kernel void is_causal_attention_f16_gqa_qtile4(device const half *q [[buffer(0)]],
                                               device const half *k [[buffer(1)]],
                                               device const half *v [[buffer(2)]],
                                               device float *output [[buffer(3)]],
                                               constant uint &seq_len [[buffer(4)]],
                                               constant uint &num_heads [[buffer(5)]],
                                               constant uint &num_kv_heads [[buffer(6)]],
                                               constant uint &head_dim [[buffer(7)]],
                                               uint query_block_head [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint threads [[threads_per_threadgroup]]) {
    const uint query_blocks = (seq_len + IS_CAUSAL_ATTENTION_Q_TILE - 1) /
                              IS_CAUSAL_ATTENTION_Q_TILE;
    const uint group_count = query_blocks * num_heads;
    if (query_block_head >= group_count ||
        head_dim > IS_CAUSAL_ATTENTION_MAX_HEAD_DIM ||
        threads < IS_ATTENTION_MAX_THREADS) {
        return;
    }

    threadgroup float score_partials[IS_ATTENTION_MAX_THREADS];
    threadgroup float scores[IS_CAUSAL_ATTENTION_Q_TILE * IS_CAUSAL_ATTENTION_K_TILE];
    threadgroup float output_acc[IS_CAUSAL_ATTENTION_Q_TILE * IS_CAUSAL_ATTENTION_MAX_HEAD_DIM];
    threadgroup float row_max[IS_CAUSAL_ATTENTION_Q_TILE];
    threadgroup float row_denominator[IS_CAUSAL_ATTENTION_Q_TILE];
    threadgroup float tile_max[IS_CAUSAL_ATTENTION_Q_TILE];
    threadgroup float tile_denominator[IS_CAUSAL_ATTENTION_Q_TILE];
    threadgroup float previous_scale[IS_CAUSAL_ATTENTION_Q_TILE];
    threadgroup float tile_scale[IS_CAUSAL_ATTENTION_Q_TILE];

    const uint head = query_block_head % num_heads;
    const uint query_block = query_block_head / num_heads;
    const uint query_start = query_block * IS_CAUSAL_ATTENTION_Q_TILE;
    const uint valid_queries = min(IS_CAUSAL_ATTENTION_Q_TILE, seq_len - query_start);
    const uint max_query_pos = query_start + valid_queries - 1;
    const uint kv_head = head * num_kv_heads / num_heads;
    const float scale = rsqrt(float(head_dim));

    for (uint index = tid; index < valid_queries * head_dim; index += threads) {
        output_acc[index] = 0.0f;
    }
    if (tid < IS_CAUSAL_ATTENTION_Q_TILE) {
        row_max[tid] = -INFINITY;
        row_denominator[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint score_dim_lane = tid % IS_CAUSAL_ATTENTION_QTILE_SCORE_DIM_THREADS;
    const uint score_index = tid / IS_CAUSAL_ATTENTION_QTILE_SCORE_DIM_THREADS;
    const uint score_key_lane = score_index % IS_CAUSAL_ATTENTION_K_TILE;
    const uint score_query_lane = score_index / IS_CAUSAL_ATTENTION_K_TILE;

    for (uint tile_start = 0; tile_start <= max_query_pos;
         tile_start += IS_CAUSAL_ATTENTION_K_TILE) {
        const uint remaining = seq_len - tile_start;
        const uint tile_len = min(IS_CAUSAL_ATTENTION_K_TILE, remaining);
        const uint query_pos = query_start + score_query_lane;
        const uint key_pos = tile_start + score_key_lane;
        const bool active_score = score_query_lane < valid_queries &&
                                  score_key_lane < tile_len &&
                                  key_pos <= query_pos;
        float partial_score = 0.0f;
        if (active_score) {
            const uint q_base = (query_pos * num_heads + head) * head_dim;
            const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            for (uint dim = score_dim_lane; dim < head_dim;
                 dim += IS_CAUSAL_ATTENTION_QTILE_SCORE_DIM_THREADS) {
                partial_score += float(q[q_base + dim]) * float(k[k_base + dim]);
            }
        }
        score_partials[tid] = partial_score;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = IS_CAUSAL_ATTENTION_QTILE_SCORE_DIM_THREADS >> 1; stride > 0;
             stride >>= 1) {
            if (active_score && score_dim_lane < stride) {
                score_partials[tid] += score_partials[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (score_query_lane < IS_CAUSAL_ATTENTION_Q_TILE &&
            score_key_lane < IS_CAUSAL_ATTENTION_K_TILE && score_dim_lane == 0) {
            const uint packed_score_index = score_query_lane * IS_CAUSAL_ATTENTION_K_TILE +
                                            score_key_lane;
            scores[packed_score_index] = active_score ? score_partials[tid] * scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < IS_CAUSAL_ATTENTION_Q_TILE) {
            float local_tile_max = -INFINITY;
            if (tid < valid_queries) {
                const uint score_base = tid * IS_CAUSAL_ATTENTION_K_TILE;
                for (uint key_lane = 0; key_lane < tile_len; ++key_lane) {
                    local_tile_max = max(local_tile_max, scores[score_base + key_lane]);
                }
            }
            tile_max[tid] = local_tile_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < IS_CAUSAL_ATTENTION_Q_TILE) {
            float local_tile_denominator = 0.0f;
            if (tid < valid_queries && tile_max[tid] != -INFINITY) {
                const uint score_base = tid * IS_CAUSAL_ATTENTION_K_TILE;
                for (uint key_lane = 0; key_lane < tile_len; ++key_lane) {
                    const float score = scores[score_base + key_lane];
                    const float weight = score == -INFINITY ? 0.0f : exp(score - tile_max[tid]);
                    scores[score_base + key_lane] = weight;
                    local_tile_denominator += weight;
                }
            }
            tile_denominator[tid] = local_tile_denominator;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < IS_CAUSAL_ATTENTION_Q_TILE) {
            const float previous_max = row_max[tid];
            const float previous_denominator = row_denominator[tid];
            const float next_max = max(previous_max, tile_max[tid]);
            previous_scale[tid] = previous_denominator == 0.0f ? 0.0f
                                                               : exp(previous_max - next_max);
            tile_scale[tid] = tile_denominator[tid] == 0.0f ? 0.0f
                                                            : exp(tile_max[tid] - next_max);
            row_max[tid] = next_max;
            row_denominator[tid] = previous_denominator * previous_scale[tid] +
                                   tile_denominator[tid] * tile_scale[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint index = tid; index < valid_queries * head_dim; index += threads) {
            const uint query_lane = index / head_dim;
            const uint dim = index - query_lane * head_dim;
            const uint query_pos_for_lane = query_start + query_lane;
            float tile_weighted_sum = 0.0f;
            const uint score_base = query_lane * IS_CAUSAL_ATTENTION_K_TILE;
            for (uint key_lane = 0; key_lane < tile_len; ++key_lane) {
                const uint key_pos_for_lane = tile_start + key_lane;
                if (key_pos_for_lane <= query_pos_for_lane) {
                    const uint v_base = (key_pos_for_lane * num_kv_heads + kv_head) * head_dim;
                    tile_weighted_sum += scores[score_base + key_lane] * float(v[v_base + dim]);
                }
            }
            output_acc[index] = output_acc[index] * previous_scale[query_lane] +
                                tile_weighted_sum * tile_scale[query_lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint index = tid; index < valid_queries * head_dim; index += threads) {
        const uint query_lane = index / head_dim;
        const uint dim = index - query_lane * head_dim;
        const uint query_pos = query_start + query_lane;
        const uint output_base = (query_pos * num_heads + head) * head_dim;
        output[output_base + dim] = output_acc[index] / row_denominator[query_lane];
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
    threadgroup float partial_sums[IS_ATTENTION_MAX_THREADS];
    threadgroup float weighted_partials[IS_ATTENTION_MAX_THREADS];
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
    const uint value_segments = max(1u, threads / head_dim);
    const uint value_dim = tid % head_dim;
    const uint value_segment = tid / head_dim;
    if (value_segment < value_segments) {
        float weighted_sum = 0.0f;
        for (uint key_pos = value_segment; key_pos < kv_len; key_pos += value_segments) {
            const uint v_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            weighted_sum += (scores[key_pos] / denominator) * v[v_base + value_dim];
        }
        weighted_partials[tid] = weighted_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint dim = tid; dim < head_dim; dim += threads) {
        float weighted_sum = 0.0f;
        for (uint segment = 0; segment < value_segments; ++segment) {
            weighted_sum += weighted_partials[segment * head_dim + dim];
        }
        output[q_base + dim] = weighted_sum;
    }
}

kernel void is_decode_attention_f32_tiled(device const float *q [[buffer(0)]],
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
    if (head >= num_heads || head_dim > IS_DECODE_ATTENTION_MAX_HEAD_DIM) {
        return;
    }

    threadgroup float scores[IS_DECODE_ATTENTION_TILE_SIZE];
    threadgroup float partial_sums[IS_ATTENTION_MAX_THREADS];
    threadgroup float output_acc[IS_DECODE_ATTENTION_MAX_HEAD_DIM];
    threadgroup float weighted_partials[IS_ATTENTION_MAX_THREADS];
    threadgroup float combine[4];
    const uint kv_head = head * num_kv_heads / num_heads;
    const uint q_base = head * head_dim;
    const float scale = rsqrt(float(head_dim));

    for (uint dim = tid; dim < head_dim; dim += threads) {
        output_acc[dim] = 0.0f;
    }
    if (tid == 0) {
        combine[0] = -INFINITY;
        combine[1] = 0.0f;
        combine[2] = 0.0f;
        combine[3] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tile_start = 0; tile_start < kv_len; tile_start += IS_DECODE_ATTENTION_TILE_SIZE) {
        const uint remaining = kv_len - tile_start;
        const uint tile_len = min(remaining, IS_DECODE_ATTENTION_TILE_SIZE);

        float local_max = -INFINITY;
        for (uint local_pos = tid; local_pos < tile_len; local_pos += threads) {
            const uint key_pos = tile_start + local_pos;
            const uint k_base = (key_pos * num_kv_heads + kv_head) * head_dim;
            float score = 0.0f;
            for (uint score_dim = 0; score_dim < head_dim; ++score_dim) {
                score += q[q_base + score_dim] * k[k_base + score_dim];
            }
            const float scaled_score = score * scale;
            scores[local_pos] = scaled_score;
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

        const float tile_max = partial_sums[0];
        float local_denominator = 0.0f;
        for (uint local_pos = tid; local_pos < tile_len; local_pos += threads) {
            const float weight = exp(scores[local_pos] - tile_max);
            scores[local_pos] = weight;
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

        const float tile_denominator = partial_sums[0];
        if (tid == 0) {
            const float previous_max = combine[0];
            const float previous_denominator = combine[1];
            const float next_max = max(previous_max, tile_max);
            const float previous_scale = previous_denominator == 0.0f
                                             ? 0.0f
                                             : exp(previous_max - next_max);
            const float tile_scale = exp(tile_max - next_max);
            combine[0] = next_max;
            combine[1] = previous_denominator * previous_scale +
                         tile_denominator * tile_scale;
            combine[2] = previous_scale;
            combine[3] = tile_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float previous_scale = combine[2];
        const float tile_scale = combine[3];
        const uint value_segments = max(1u, threads / head_dim);
        const uint value_dim = tid % head_dim;
        const uint value_segment = tid / head_dim;
        if (value_segment < value_segments) {
            float tile_weighted_sum = 0.0f;
            for (uint local_pos = value_segment; local_pos < tile_len; local_pos += value_segments) {
                const uint key_pos = tile_start + local_pos;
                const uint v_base = (key_pos * num_kv_heads + kv_head) * head_dim;
                tile_weighted_sum += scores[local_pos] * v[v_base + value_dim];
            }
            weighted_partials[tid] = tile_weighted_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dim = tid; dim < head_dim; dim += threads) {
            float tile_weighted_sum = 0.0f;
            for (uint segment = 0; segment < value_segments; ++segment) {
                tile_weighted_sum += weighted_partials[segment * head_dim + dim];
            }
            output_acc[dim] = output_acc[dim] * previous_scale +
                              tile_weighted_sum * tile_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float denominator = combine[1];
    for (uint dim = tid; dim < head_dim; dim += threads) {
        output[q_base + dim] = output_acc[dim] / denominator;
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

kernel void is_linear_q4_f16_cache_f32(device const float *input [[buffer(0)]],
                                       device const half *weight [[buffer(1)]],
                                       device const float *bias [[buffer(2)]],
                                       device float *output [[buffer(3)]],
                                       constant uint &batch_size [[buffer(4)]],
                                       constant uint &in_features [[buffer(5)]],
                                       constant uint &out_features [[buffer(6)]],
                                       constant uint &has_bias [[buffer(7)]],
                                       device const float *residual [[buffer(8)]],
                                       constant uint &has_residual [[buffer(9)]],
                                       uint2 tile [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort simdgroup_id [[simdgroup_index_in_threadgroup]]) {
    const uint batch_tile = 8;
    const uint out_tile_per_simdgroup = 8;
    const uint simdgroups_per_threadgroup = 4;
    const uint out_tile = out_tile_per_simdgroup * simdgroups_per_threadgroup;
    const uint k_tile = 32;
    const uint k_subtile = 8;
    const uint first_out_col = tile.x * out_tile;
    const uint first_row = tile.y * batch_tile;
    const uint simdgroup_out_col = first_out_col + (uint)simdgroup_id * out_tile_per_simdgroup;

    threadgroup half input_tile[256];
    threadgroup half weight_tile[1024];
    threadgroup float output_tile[256];
    simdgroup_half8x8 input_matrix;
    simdgroup_half8x8 weight_matrix;
    simdgroup_float8x8 accum = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (uint k_base = 0; k_base < in_features; k_base += k_tile) {
        for (uint tile_index = (uint)tid; tile_index < 256; tile_index += 128) {
            const uint k_block = tile_index / 64;
            const uint inner = tile_index - k_block * 64;
            const uint tile_row = inner / k_subtile;
            const uint tile_col = inner - tile_row * k_subtile;
            const uint input_row = first_row + tile_row;
            const uint input_col = k_base + k_block * k_subtile + tile_col;

            input_tile[tile_index] =
                input_row < batch_size && input_col < in_features
                    ? half(input[input_row * in_features + input_col])
                    : half(0.0f);
        }
        for (uint tile_index = (uint)lane; tile_index < 256; tile_index += 32) {
            const uint k_block = tile_index / 64;
            const uint inner = tile_index - k_block * 64;
            const uint tile_row = inner / k_subtile;
            const uint tile_col = inner - tile_row * k_subtile;
            const uint weight_k = k_base + k_block * k_subtile + tile_row;
            const uint out_col = simdgroup_out_col + tile_col;

            weight_tile[(uint)simdgroup_id * 256 + tile_index] =
                out_col < out_features && weight_k < in_features
                    ? weight[out_col * in_features + weight_k]
                    : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *simdgroup_weight_tile =
            weight_tile + (uint)simdgroup_id * 256;
        for (uint k_block = 0; k_block < 4; ++k_block) {
            simdgroup_load(input_matrix, input_tile + k_block * 64, k_subtile, 0, false);
            simdgroup_load(weight_matrix, simdgroup_weight_tile + k_block * 64, k_subtile, 0, false);
            simdgroup_multiply_accumulate(accum, input_matrix, weight_matrix, accum);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(accum, output_tile + (uint)simdgroup_id * 64, k_subtile, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tile_index = (uint)lane; tile_index < 64; tile_index += 32) {
        const uint tile_row = tile_index / k_subtile;
        const uint tile_col = tile_index - tile_row * k_subtile;
        const uint row = first_row + tile_row;
        const uint out_col = simdgroup_out_col + tile_col;
        if (row < batch_size && out_col < out_features) {
            const uint output_index = row * out_features + out_col;
            output[output_index] =
                output_tile[(uint)simdgroup_id * 64 + tile_index] +
                (has_bias != 0 ? bias[out_col] : 0.0f) +
                (has_residual != 0 ? residual[output_index] : 0.0f);
        }
    }
}

inline float is_q4_load16_prescaled(device const float *input, thread float *x_thread) {
    const float x0 = input[0];
    const float x1 = input[1];
    const float x2 = input[2];
    const float x3 = input[3];
    const float x4 = input[4];
    const float x5 = input[5];
    const float x6 = input[6];
    const float x7 = input[7];
    const float x8 = input[8];
    const float x9 = input[9];
    const float x10 = input[10];
    const float x11 = input[11];
    const float x12 = input[12];
    const float x13 = input[13];
    const float x14 = input[14];
    const float x15 = input[15];
    x_thread[0] = x0;
    x_thread[1] = x1 * 0.0625f;
    x_thread[2] = x2 * 0.00390625f;
    x_thread[3] = x3 * 0.000244140625f;
    x_thread[4] = x4;
    x_thread[5] = x5 * 0.0625f;
    x_thread[6] = x6 * 0.00390625f;
    x_thread[7] = x7 * 0.000244140625f;
    x_thread[8] = x8;
    x_thread[9] = x9 * 0.0625f;
    x_thread[10] = x10 * 0.00390625f;
    x_thread[11] = x11 * 0.000244140625f;
    x_thread[12] = x12;
    x_thread[13] = x13 * 0.0625f;
    x_thread[14] = x14 * 0.00390625f;
    x_thread[15] = x15 * 0.000244140625f;
    return x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 +
           x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15;
}

inline float is_q4_dot16_prescaled(device const uchar *qweight, thread const float *x_thread) {
    const device ushort *packed = (const device ushort *)qweight;
    const ushort packed0 = packed[0];
    const ushort packed1 = packed[1];
    const ushort packed2 = packed[2];
    const ushort packed3 = packed[3];
    float code_dot = 0.0f;
    code_dot +=
        x_thread[0] * float((uint)(packed0 & 0x000f)) +
        x_thread[1] * float((uint)(packed0 & 0x00f0)) +
        x_thread[2] * float((uint)(packed0 & 0x0f00)) +
        x_thread[3] * float((uint)(packed0 & 0xf000));
    code_dot +=
        x_thread[4] * float((uint)(packed1 & 0x000f)) +
        x_thread[5] * float((uint)(packed1 & 0x00f0)) +
        x_thread[6] * float((uint)(packed1 & 0x0f00)) +
        x_thread[7] * float((uint)(packed1 & 0xf000));
    code_dot +=
        x_thread[8] * float((uint)(packed2 & 0x000f)) +
        x_thread[9] * float((uint)(packed2 & 0x00f0)) +
        x_thread[10] * float((uint)(packed2 & 0x0f00)) +
        x_thread[11] * float((uint)(packed2 & 0xf000));
    code_dot +=
        x_thread[12] * float((uint)(packed3 & 0x000f)) +
        x_thread[13] * float((uint)(packed3 & 0x00f0)) +
        x_thread[14] * float((uint)(packed3 & 0x0f00)) +
        x_thread[15] * float((uint)(packed3 & 0xf000));
    return code_dot;
}

kernel void is_linear_q4_f32_qmv_fast(device const float *input [[buffer(0)]],
                                      device const uchar *qweight [[buffer(1)]],
                                      device const float *qscales [[buffer(2)]],
                                      device const float *qbiases [[buffer(3)]],
                                      device const float *bias [[buffer(4)]],
                                      device float *output [[buffer(5)]],
                                      constant uint &batch_size [[buffer(6)]],
                                      constant uint &in_features [[buffer(7)]],
                                      constant uint &out_features [[buffer(8)]],
                                      constant uint &groups_per_row [[buffer(9)]],
                                      constant uint &has_bias [[buffer(10)]],
                                      uint2 gid [[threadgroup_position_in_grid]],
                                      ushort simdgroup_id [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint values_per_thread = 16;
    const uint block_size = values_per_thread * 32;
    const uint results_per_simdgroup = 4;
    const uint simdgroups_per_threadgroup = 4;
    const uint out_tile = results_per_simdgroup * simdgroups_per_threadgroup;
    const uint group_size = 64;
    const uint row = gid.x;
    const uint first_out_col = gid.y * out_tile + ((uint)simdgroup_id) * results_per_simdgroup;
    if (row >= batch_size) {
        return;
    }

    float x_thread[16];
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint weight_row_bytes = in_features >> 1;
    const uint lane_value_offset = ((uint)lane) * values_per_thread;
    device const float *x = input + row * in_features + lane_value_offset;
    device const uchar *packed = qweight + first_out_col * weight_row_bytes + ((uint)lane) * 8;
    device const float *scales =
        qscales + first_out_col * groups_per_row + ((uint)lane) / 4;
    device const float *offsets =
        qbiases + first_out_col * groups_per_row + ((uint)lane) / 4;

    for (uint k_base = 0; k_base < in_features; k_base += block_size) {
        float input_sum = 0.0f;
        for (uint offset = 0; offset < values_per_thread; offset += 4) {
            const float x0 = x[offset];
            const float x1 = x[offset + 1];
            const float x2 = x[offset + 2];
            const float x3 = x[offset + 3];
            input_sum += x0 + x1 + x2 + x3;
            x_thread[offset] = x0;
            x_thread[offset + 1] = x1 * 0.0625f;
            x_thread[offset + 2] = x2 * 0.00390625f;
            x_thread[offset + 3] = x3 * 0.000244140625f;
        }
        for (uint out_offset = 0; out_offset < results_per_simdgroup; ++out_offset) {
            const uint row_offset = out_offset * weight_row_bytes;
            const uint group_offset = out_offset * groups_per_row;
            const device ushort *packed_codes =
                (const device ushort *)(packed + row_offset);
            float code_dot = 0.0f;
            for (uint pack_index = 0; pack_index < 4; ++pack_index) {
                const ushort codes = packed_codes[pack_index];
                const uint x_offset = pack_index * 4;
                code_dot +=
                    x_thread[x_offset] * float((uint)(codes & 0x000f)) +
                    x_thread[x_offset + 1] * float((uint)(codes & 0x00f0)) +
                    x_thread[x_offset + 2] * float((uint)(codes & 0x0f00)) +
                    x_thread[x_offset + 3] * float((uint)(codes & 0xf000));
            }
            result[out_offset] += code_dot * scales[group_offset] + input_sum * offsets[group_offset];
        }
        packed += block_size >> 1;
        scales += block_size / group_size;
        offsets += block_size / group_size;
        x += block_size;
    }

    for (uint out_offset = 0; out_offset < results_per_simdgroup; ++out_offset) {
        const uint out_col = first_out_col + out_offset;
        const float reduced = simd_sum(result[out_offset]);
        if (lane == 0) {
            output[row * out_features + out_col] = reduced;
        }
    }
}

kernel void is_linear_q4_f32_qmv_fast_residual(device const float *input [[buffer(0)]],
                                               device const uchar *qweight [[buffer(1)]],
                                               device const float *qscales [[buffer(2)]],
                                               device const float *qbiases [[buffer(3)]],
                                               device const float *residual [[buffer(4)]],
                                               device float *output [[buffer(5)]],
                                               constant uint &batch_size [[buffer(6)]],
                                               constant uint &in_features [[buffer(7)]],
                                               constant uint &out_features [[buffer(8)]],
                                               constant uint &groups_per_row [[buffer(9)]],
                                               uint2 gid [[threadgroup_position_in_grid]],
                                               ushort simdgroup_id [[simdgroup_index_in_threadgroup]],
                                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint values_per_thread = 16;
    const uint block_size = values_per_thread * 32;
    const uint results_per_simdgroup = 4;
    const uint simdgroups_per_threadgroup = 4;
    const uint out_tile = results_per_simdgroup * simdgroups_per_threadgroup;
    const uint group_size = 64;
    const uint row = gid.x;
    const uint first_out_col = gid.y * out_tile + ((uint)simdgroup_id) * results_per_simdgroup;
    if (row >= batch_size) {
        return;
    }

    float x_thread[16];
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint weight_row_bytes = in_features >> 1;
    const uint lane_value_offset = ((uint)lane) * values_per_thread;
    device const float *x = input + row * in_features + lane_value_offset;
    device const uchar *packed = qweight + first_out_col * weight_row_bytes + ((uint)lane) * 8;
    device const float *scales =
        qscales + first_out_col * groups_per_row + ((uint)lane) / 4;
    device const float *offsets =
        qbiases + first_out_col * groups_per_row + ((uint)lane) / 4;

    for (uint k_base = 0; k_base < in_features; k_base += block_size) {
        float input_sum = 0.0f;
        for (uint offset = 0; offset < values_per_thread; offset += 4) {
            const float x0 = x[offset];
            const float x1 = x[offset + 1];
            const float x2 = x[offset + 2];
            const float x3 = x[offset + 3];
            input_sum += x0 + x1 + x2 + x3;
            x_thread[offset] = x0;
            x_thread[offset + 1] = x1 * 0.0625f;
            x_thread[offset + 2] = x2 * 0.00390625f;
            x_thread[offset + 3] = x3 * 0.000244140625f;
        }
        for (uint out_offset = 0; out_offset < results_per_simdgroup; ++out_offset) {
            const uint row_offset = out_offset * weight_row_bytes;
            const uint group_offset = out_offset * groups_per_row;
            const device ushort *packed_codes =
                (const device ushort *)(packed + row_offset);
            float code_dot = 0.0f;
            for (uint pack_index = 0; pack_index < 4; ++pack_index) {
                const ushort codes = packed_codes[pack_index];
                const uint x_offset = pack_index * 4;
                code_dot +=
                    x_thread[x_offset] * float((uint)(codes & 0x000f)) +
                    x_thread[x_offset + 1] * float((uint)(codes & 0x00f0)) +
                    x_thread[x_offset + 2] * float((uint)(codes & 0x0f00)) +
                    x_thread[x_offset + 3] * float((uint)(codes & 0xf000));
            }
            result[out_offset] += code_dot * scales[group_offset] + input_sum * offsets[group_offset];
        }
        packed += block_size >> 1;
        scales += block_size / group_size;
        offsets += block_size / group_size;
        x += block_size;
    }

    for (uint out_offset = 0; out_offset < results_per_simdgroup; ++out_offset) {
        const uint out_col = first_out_col + out_offset;
        const float reduced = simd_sum(result[out_offset]);
        if (lane == 0) {
            const uint output_index = row * out_features + out_col;
            output[output_index] = reduced + residual[output_index];
        }
    }
}

kernel void is_linear_q4_f32_qmv_fast_b4(device const float *input [[buffer(0)]],
                                         device const uchar *qweight [[buffer(1)]],
                                         device const float *qscales [[buffer(2)]],
                                         device const float *qbiases [[buffer(3)]],
                                         device const float *bias [[buffer(4)]],
                                         device float *output [[buffer(5)]],
                                         constant uint &in_features [[buffer(6)]],
                                         constant uint &out_features [[buffer(7)]],
                                         constant uint &groups_per_row [[buffer(8)]],
                                         constant uint &has_bias [[buffer(9)]],
                                         uint gid [[threadgroup_position_in_grid]],
                                         ushort simdgroup_id [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint values_per_thread = 16;
    const uint block_size = values_per_thread * 32;
    const uint results_per_simdgroup = 4;
    const uint simdgroups_per_threadgroup = 2;
    const uint out_tile = results_per_simdgroup * simdgroups_per_threadgroup;
    const uint group_size = 64;
    const uint first_out_col = gid * out_tile + ((uint)simdgroup_id) * results_per_simdgroup;

    float x_thread[4][16];
    float input_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float result[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    };
    const uint weight_row_bytes = in_features >> 1;

    for (uint k_base = 0; k_base < in_features; k_base += block_size) {
        const uint lane_input_offset = k_base + ((uint)lane) * values_per_thread;
        for (uint row = 0; row < 4; ++row) {
            const uint input_base = row * in_features + lane_input_offset;
            input_sum[row] = 0.0f;
            for (uint offset = 0; offset < values_per_thread; offset += 4) {
                const float x0 = input[input_base + offset];
                const float x1 = input[input_base + offset + 1];
                const float x2 = input[input_base + offset + 2];
                const float x3 = input[input_base + offset + 3];
                input_sum[row] += x0 + x1 + x2 + x3;
                x_thread[row][offset] = x0;
                x_thread[row][offset + 1] = x1 * 0.0625f;
                x_thread[row][offset + 2] = x2 * 0.00390625f;
                x_thread[row][offset + 3] = x3 * 0.000244140625f;
            }
        }

        const uint group_offset = (k_base / group_size) + ((uint)lane) / 4;
        const uint weight_byte_offset = (k_base >> 1) + ((uint)lane) * 8;
        for (uint out_offset = 0; out_offset < results_per_simdgroup; ++out_offset) {
            const uint out_col = first_out_col + out_offset;
            const device ushort *packed =
                (const device ushort *)(qweight + out_col * weight_row_bytes + weight_byte_offset);
            float code_dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint pack_index = 0; pack_index < 4; ++pack_index) {
                const ushort packed_codes = packed[pack_index];
                const uint x_offset = pack_index * 4;
                const float code0 = float((uint)(packed_codes & 0x000f));
                const float code1 = float((uint)(packed_codes & 0x00f0));
                const float code2 = float((uint)(packed_codes & 0x0f00));
                const float code3 = float((uint)(packed_codes & 0xf000));
                for (uint row = 0; row < 4; ++row) {
                    code_dot[row] +=
                        x_thread[row][x_offset] * code0 +
                        x_thread[row][x_offset + 1] * code1 +
                        x_thread[row][x_offset + 2] * code2 +
                        x_thread[row][x_offset + 3] * code3;
                }
            }
            const uint metadata_index = out_col * groups_per_row + group_offset;
            const float scale = qscales[metadata_index];
            const float offset = qbiases[metadata_index];
            for (uint row = 0; row < 4; ++row) {
                result[row][out_offset] += code_dot[row] * scale + input_sum[row] * offset;
            }
        }
    }

    for (uint out_offset = 0; out_offset < results_per_simdgroup; ++out_offset) {
        const uint out_col = first_out_col + out_offset;
        for (uint row = 0; row < 4; ++row) {
            const float reduced = simd_sum(result[row][out_offset]);
            if (lane == 0) {
                output[row * out_features + out_col] = reduced;
            }
        }
    }
}

kernel void is_linear_q4_f32_qmv_fast_b2(device const float *input [[buffer(0)]],
                                         device const uchar *qweight [[buffer(1)]],
                                         device const float *qscales [[buffer(2)]],
                                         device const float *qbiases [[buffer(3)]],
                                         device const float *bias [[buffer(4)]],
                                         device float *output [[buffer(5)]],
                                         constant uint &in_features [[buffer(6)]],
                                         constant uint &out_features [[buffer(7)]],
                                         constant uint &groups_per_row [[buffer(8)]],
                                         constant uint &has_bias [[buffer(9)]],
                                         uint2 gid [[threadgroup_position_in_grid]],
                                         ushort simdgroup_id [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint values_per_thread = 16;
    const uint block_size = values_per_thread * 32;
    const uint results_per_simdgroup = 4;
    const uint simdgroups_per_threadgroup = 2;
    const uint out_tile = results_per_simdgroup * simdgroups_per_threadgroup;
    const uint group_size = 64;
    const uint first_row = gid.x * 2;
    const uint first_out_col = gid.y * out_tile + ((uint)simdgroup_id) * results_per_simdgroup;

    float x_thread[2][16];
    float input_sum[2] = {0.0f, 0.0f};
    float result[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    };
    const uint weight_row_bytes = in_features >> 1;

    for (uint k_base = 0; k_base < in_features; k_base += block_size) {
        const uint lane_input_offset = k_base + ((uint)lane) * values_per_thread;
        for (uint row_offset = 0; row_offset < 2; ++row_offset) {
            const uint input_base = (first_row + row_offset) * in_features + lane_input_offset;
            input_sum[row_offset] = 0.0f;
            for (uint offset = 0; offset < values_per_thread; offset += 4) {
                const float x0 = input[input_base + offset];
                const float x1 = input[input_base + offset + 1];
                const float x2 = input[input_base + offset + 2];
                const float x3 = input[input_base + offset + 3];
                input_sum[row_offset] += x0 + x1 + x2 + x3;
                x_thread[row_offset][offset] = x0;
                x_thread[row_offset][offset + 1] = x1 * 0.0625f;
                x_thread[row_offset][offset + 2] = x2 * 0.00390625f;
                x_thread[row_offset][offset + 3] = x3 * 0.000244140625f;
            }
        }

        const uint group_offset = (k_base / group_size) + ((uint)lane) / 4;
        const uint weight_byte_offset = (k_base >> 1) + ((uint)lane) * 8;
        for (uint out_offset = 0; out_offset < results_per_simdgroup; ++out_offset) {
            const uint out_col = first_out_col + out_offset;
            const device ushort *packed =
                (const device ushort *)(qweight + out_col * weight_row_bytes + weight_byte_offset);
            float code_dot[2] = {0.0f, 0.0f};
            for (uint pack_index = 0; pack_index < 4; ++pack_index) {
                const ushort packed_codes = packed[pack_index];
                const uint x_offset = pack_index * 4;
                const float code0 = float((uint)(packed_codes & 0x000f));
                const float code1 = float((uint)(packed_codes & 0x00f0));
                const float code2 = float((uint)(packed_codes & 0x0f00));
                const float code3 = float((uint)(packed_codes & 0xf000));
                for (uint row_offset = 0; row_offset < 2; ++row_offset) {
                    code_dot[row_offset] +=
                        x_thread[row_offset][x_offset] * code0 +
                        x_thread[row_offset][x_offset + 1] * code1 +
                        x_thread[row_offset][x_offset + 2] * code2 +
                        x_thread[row_offset][x_offset + 3] * code3;
                }
            }
            const uint metadata_index = out_col * groups_per_row + group_offset;
            const float scale = qscales[metadata_index];
            const float offset = qbiases[metadata_index];
            for (uint row_offset = 0; row_offset < 2; ++row_offset) {
                result[row_offset][out_offset] +=
                    code_dot[row_offset] * scale + input_sum[row_offset] * offset;
            }
        }
    }

    for (uint out_offset = 0; out_offset < results_per_simdgroup; ++out_offset) {
        const uint out_col = first_out_col + out_offset;
        for (uint row_offset = 0; row_offset < 2; ++row_offset) {
            const float reduced = simd_sum(result[row_offset][out_offset]);
            if (lane == 0) {
                output[(first_row + row_offset) * out_features + out_col] = reduced;
            }
        }
    }
}

kernel void is_linear_q4_f32_qmv_fast_splitk(device const float *input [[buffer(0)]],
                                             device const uchar *qweight [[buffer(1)]],
                                             device const float *qscales [[buffer(2)]],
                                             device const float *qbiases [[buffer(3)]],
                                             device float *partial_output [[buffer(4)]],
                                             constant uint &batch_size [[buffer(5)]],
                                             constant uint &in_features [[buffer(6)]],
                                             constant uint &out_features [[buffer(7)]],
                                             constant uint &groups_per_row [[buffer(8)]],
                                             constant uint &split_count [[buffer(9)]],
                                             uint3 gid [[threadgroup_position_in_grid]],
                                             ushort simdgroup_id [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint values_per_thread = 16;
    const uint block_size = values_per_thread * 32;
    const uint results_per_simdgroup = 4;
    const uint simdgroups_per_threadgroup = 2;
    const uint out_tile = results_per_simdgroup * simdgroups_per_threadgroup;
    const uint group_size = 64;
    const uint row = gid.x;
    const uint first_out_col = gid.y * out_tile + ((uint)simdgroup_id) * results_per_simdgroup;
    const uint split = gid.z;
    const uint block_count = in_features / block_size;
    const uint blocks_per_split = block_count / split_count;
    const uint first_block = split * blocks_per_split;
    const uint last_block = first_block + blocks_per_split;

    float x_thread[16];
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint row_input_base = row * in_features;
    const uint weight_row_bytes = in_features >> 1;

    for (uint block = first_block; block < last_block; ++block) {
        const uint k_base = block * block_size;
        const uint input_base = row_input_base + k_base + ((uint)lane) * values_per_thread;
        float input_sum = 0.0f;
        #pragma unroll
        for (uint offset = 0; offset < values_per_thread; offset += 4) {
            const float x0 = input[input_base + offset];
            const float x1 = input[input_base + offset + 1];
            const float x2 = input[input_base + offset + 2];
            const float x3 = input[input_base + offset + 3];
            input_sum += x0 + x1 + x2 + x3;
            x_thread[offset] = x0;
            x_thread[offset + 1] = x1 * 0.0625f;
            x_thread[offset + 2] = x2 * 0.00390625f;
            x_thread[offset + 3] = x3 * 0.000244140625f;
        }

        const uint group_offset = (k_base / group_size) + ((uint)lane) / 4;
        const uint weight_byte_offset = (k_base >> 1) + ((uint)lane) * 8;
        #pragma unroll
        for (uint out_offset = 0; out_offset < results_per_simdgroup; ++out_offset) {
            const uint out_col = first_out_col + out_offset;
            const device ushort *packed =
                (const device ushort *)(qweight + out_col * weight_row_bytes + weight_byte_offset);
            float code_dot = 0.0f;
            const ushort packed0 = packed[0];
            const ushort packed1 = packed[1];
            const ushort packed2 = packed[2];
            const ushort packed3 = packed[3];
            code_dot +=
                x_thread[0] * float((uint)(packed0 & 0x000f)) +
                x_thread[1] * float((uint)(packed0 & 0x00f0)) +
                x_thread[2] * float((uint)(packed0 & 0x0f00)) +
                x_thread[3] * float((uint)(packed0 & 0xf000));
            code_dot +=
                x_thread[4] * float((uint)(packed1 & 0x000f)) +
                x_thread[5] * float((uint)(packed1 & 0x00f0)) +
                x_thread[6] * float((uint)(packed1 & 0x0f00)) +
                x_thread[7] * float((uint)(packed1 & 0xf000));
            code_dot +=
                x_thread[8] * float((uint)(packed2 & 0x000f)) +
                x_thread[9] * float((uint)(packed2 & 0x00f0)) +
                x_thread[10] * float((uint)(packed2 & 0x0f00)) +
                x_thread[11] * float((uint)(packed2 & 0xf000));
            code_dot +=
                x_thread[12] * float((uint)(packed3 & 0x000f)) +
                x_thread[13] * float((uint)(packed3 & 0x00f0)) +
                x_thread[14] * float((uint)(packed3 & 0x0f00)) +
                x_thread[15] * float((uint)(packed3 & 0xf000));
            const uint metadata_index = out_col * groups_per_row + group_offset;
            result[out_offset] +=
                code_dot * qscales[metadata_index] + input_sum * qbiases[metadata_index];
        }
    }

    for (uint out_offset = 0; out_offset < results_per_simdgroup; ++out_offset) {
        const uint out_col = first_out_col + out_offset;
        const float reduced = simd_sum(result[out_offset]);
        if (lane == 0) {
            partial_output[(split * batch_size + row) * out_features + out_col] = reduced;
        }
    }
}

kernel void is_linear_q4_f32_qmv_fast_splitk_reduce(device const float *partial_output [[buffer(0)]],
                                                    device const float *bias [[buffer(1)]],
                                                    device float *output [[buffer(2)]],
                                                    constant uint &batch_size [[buffer(3)]],
                                                    constant uint &out_features [[buffer(4)]],
                                                    constant uint &split_count [[buffer(5)]],
                                                    constant uint &has_bias [[buffer(6)]],
                                                    uint gid [[thread_position_in_grid]]) {
    const uint output_count = batch_size * out_features;
    if (gid >= output_count) {
        return;
    }
    const uint row = gid / out_features;
    const uint out_col = gid - row * out_features;
    float sum = 0.0f;
    if (split_count == 3) {
        sum += partial_output[row * out_features + out_col];
        sum += partial_output[(batch_size + row) * out_features + out_col];
        sum += partial_output[(2 * batch_size + row) * out_features + out_col];
    } else if (split_count == 5) {
        sum += partial_output[row * out_features + out_col];
        sum += partial_output[(batch_size + row) * out_features + out_col];
        sum += partial_output[(2 * batch_size + row) * out_features + out_col];
        sum += partial_output[(3 * batch_size + row) * out_features + out_col];
        sum += partial_output[(4 * batch_size + row) * out_features + out_col];
    } else if (split_count == 6) {
        sum += partial_output[row * out_features + out_col];
        sum += partial_output[(batch_size + row) * out_features + out_col];
        sum += partial_output[(2 * batch_size + row) * out_features + out_col];
        sum += partial_output[(3 * batch_size + row) * out_features + out_col];
        sum += partial_output[(4 * batch_size + row) * out_features + out_col];
        sum += partial_output[(5 * batch_size + row) * out_features + out_col];
    } else {
        for (uint split = 0; split < split_count; ++split) {
        sum += partial_output[(split * batch_size + row) * out_features + out_col];
        }
    }
    output[gid] = sum;
}

kernel void is_q4_input_group_sums_f32(device const float *input [[buffer(0)]],
                                       device float *group_sums [[buffer(1)]],
                                       constant uint &batch_size [[buffer(2)]],
                                       constant uint &in_features [[buffer(3)]],
                                       constant uint &groups_per_row [[buffer(4)]],
                                       uint gid [[threadgroup_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint group_size = 64;
    const uint group_count = batch_size * groups_per_row;
    if (gid >= group_count) {
        return;
    }

    const uint row = gid / groups_per_row;
    const uint group_offset = gid - row * groups_per_row;
    const uint in_col0 = group_offset * group_size + ((uint)lane << 1);
    const uint in_col1 = in_col0 + 1;
    float sum = input[row * in_features + in_col0] + input[row * in_features + in_col1];
    sum = simd_sum(sum);
    if (lane == 0) {
        group_sums[gid] = sum;
    }
}

kernel void is_linear_q4_f32_tiled_group64(device const float *input [[buffer(0)]],
                                           device const uchar *qweight [[buffer(1)]],
                                           device const float *qscales [[buffer(2)]],
                                           device const float *qbiases [[buffer(3)]],
                                           device const float *bias [[buffer(4)]],
                                           device float *output [[buffer(5)]],
                                           constant uint &batch_size [[buffer(6)]],
                                           constant uint &in_features [[buffer(7)]],
                                           constant uint &out_features [[buffer(8)]],
                                           constant uint &groups_per_row [[buffer(9)]],
                                           constant uint &has_bias [[buffer(10)]],
                                           device const float *input_group_sums [[buffer(11)]],
                                           uint gid [[threadgroup_position_in_grid]],
                                           ushort lane [[thread_index_in_simdgroup]],
                                           ushort simdgroup_id [[simdgroup_index_in_threadgroup]]) {
    const uint out_tile = 8;
    const uint group_size = 64;
    const uint ksplit_count = 4;
    const uint out_tile_count = (out_features + out_tile - 1) / out_tile;
    const uint group_count = batch_size * out_tile_count;
    if (gid >= group_count) {
        return;
    }

    const uint row = gid / out_tile_count;
    const uint first_out_col = (gid - (row * out_tile_count)) * out_tile;
    const uint out_block = ((uint)simdgroup_id) >> 2;
    const uint ksplit = ((uint)simdgroup_id) & 3;
    const uint first_block_out_col = first_out_col + out_block * 4;
    const uint pair_offset = ((uint)lane) << 1;
    threadgroup float partial_sums0[4];
    threadgroup float partial_sums1[4];
    threadgroup float partial_sums2[4];
    threadgroup float partial_sums3[4];
    threadgroup float partial_sums4[4];
    threadgroup float partial_sums5[4];
    threadgroup float partial_sums6[4];
    threadgroup float partial_sums7[4];
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    float sum4 = 0.0f;
    float sum5 = 0.0f;
    float sum6 = 0.0f;
    float sum7 = 0.0f;

    for (uint group_offset = ksplit; group_offset < groups_per_row;
         group_offset += ksplit_count) {
        const uint in_col0 = group_offset * group_size + pair_offset;
        const uint in_col1 = in_col0 + 1;
        const float input0 = input[row * in_features + in_col0];
        const float input1 = input[row * in_features + in_col1];
        const float group_input_sum = input_group_sums[row * groups_per_row + group_offset];

        const uint out_col0 = first_block_out_col;
        if (out_col0 < out_features) {
            const uint group = out_col0 * groups_per_row + group_offset;
            const float scale = qscales[group];
            const float offset = qbiases[group];
            const uchar packed = qweight[(out_col0 * in_features + in_col0) >> 1];
            const float code_dot =
                input0 * float((uint)(packed & 0x0f)) + input1 * float((uint)(packed >> 4));
            sum0 = fma(code_dot, scale, sum0);
            if (lane == 0) {
                sum0 += group_input_sum * offset;
            }
        }

        const uint out_col1 = first_block_out_col + 1;
        if (out_col1 < out_features) {
            const uint group = out_col1 * groups_per_row + group_offset;
            const float scale = qscales[group];
            const float offset = qbiases[group];
            const uchar packed = qweight[(out_col1 * in_features + in_col0) >> 1];
            const float code_dot =
                input0 * float((uint)(packed & 0x0f)) + input1 * float((uint)(packed >> 4));
            sum1 = fma(code_dot, scale, sum1);
            if (lane == 0) {
                sum1 += group_input_sum * offset;
            }
        }

        const uint out_col2 = first_block_out_col + 2;
        if (out_col2 < out_features) {
            const uint group = out_col2 * groups_per_row + group_offset;
            const float scale = qscales[group];
            const float offset = qbiases[group];
            const uchar packed = qweight[(out_col2 * in_features + in_col0) >> 1];
            const float code_dot =
                input0 * float((uint)(packed & 0x0f)) + input1 * float((uint)(packed >> 4));
            sum2 = fma(code_dot, scale, sum2);
            if (lane == 0) {
                sum2 += group_input_sum * offset;
            }
        }

        const uint out_col3 = first_block_out_col + 3;
        if (out_col3 < out_features) {
            const uint group = out_col3 * groups_per_row + group_offset;
            const float scale = qscales[group];
            const float offset = qbiases[group];
            const uchar packed = qweight[(out_col3 * in_features + in_col0) >> 1];
            const float code_dot =
                input0 * float((uint)(packed & 0x0f)) + input1 * float((uint)(packed >> 4));
            sum3 = fma(code_dot, scale, sum3);
            if (lane == 0) {
                sum3 += group_input_sum * offset;
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    if (lane == 0) {
        if (out_block == 0) {
            partial_sums0[ksplit] = sum0;
            partial_sums1[ksplit] = sum1;
            partial_sums2[ksplit] = sum2;
            partial_sums3[ksplit] = sum3;
        } else {
            partial_sums4[ksplit] = sum0;
            partial_sums5[ksplit] = sum1;
            partial_sums6[ksplit] = sum2;
            partial_sums7[ksplit] = sum3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup_id == 0) {
        sum0 = lane < ksplit_count ? partial_sums0[lane] : 0.0f;
        sum1 = lane < ksplit_count ? partial_sums1[lane] : 0.0f;
        sum2 = lane < ksplit_count ? partial_sums2[lane] : 0.0f;
        sum3 = lane < ksplit_count ? partial_sums3[lane] : 0.0f;
        sum4 = lane < ksplit_count ? partial_sums4[lane] : 0.0f;
        sum5 = lane < ksplit_count ? partial_sums5[lane] : 0.0f;
        sum6 = lane < ksplit_count ? partial_sums6[lane] : 0.0f;
        sum7 = lane < ksplit_count ? partial_sums7[lane] : 0.0f;
        sum0 = simd_sum(sum0);
        sum1 = simd_sum(sum1);
        sum2 = simd_sum(sum2);
        sum3 = simd_sum(sum3);
        sum4 = simd_sum(sum4);
        sum5 = simd_sum(sum5);
        sum6 = simd_sum(sum6);
        sum7 = simd_sum(sum7);
    }

    if (simdgroup_id == 0 && lane == 0) {
        const uint output_base = row * out_features + first_out_col;
        if (first_out_col < out_features) {
            output[output_base] = sum0 + (has_bias != 0 ? bias[first_out_col] : 0.0f);
        }
        if (first_out_col + 1 < out_features) {
            output[output_base + 1] = sum1 + (has_bias != 0 ? bias[first_out_col + 1] : 0.0f);
        }
        if (first_out_col + 2 < out_features) {
            output[output_base + 2] = sum2 + (has_bias != 0 ? bias[first_out_col + 2] : 0.0f);
        }
        if (first_out_col + 3 < out_features) {
            output[output_base + 3] = sum3 + (has_bias != 0 ? bias[first_out_col + 3] : 0.0f);
        }
        if (first_out_col + 4 < out_features) {
            output[output_base + 4] = sum4 + (has_bias != 0 ? bias[first_out_col + 4] : 0.0f);
        }
        if (first_out_col + 5 < out_features) {
            output[output_base + 5] = sum5 + (has_bias != 0 ? bias[first_out_col + 5] : 0.0f);
        }
        if (first_out_col + 6 < out_features) {
            output[output_base + 6] = sum6 + (has_bias != 0 ? bias[first_out_col + 6] : 0.0f);
        }
        if (first_out_col + 7 < out_features) {
            output[output_base + 7] = sum7 + (has_bias != 0 ? bias[first_out_col + 7] : 0.0f);
        }
    }
}

kernel void is_linear_q4_f32_tiled_group64_b4(device const float *input [[buffer(0)]],
                                              device const uchar *qweight [[buffer(1)]],
                                              device const float *qscales [[buffer(2)]],
                                              device const float *qbiases [[buffer(3)]],
                                              device const float *bias [[buffer(4)]],
                                              device float *output [[buffer(5)]],
                                              constant uint &batch_size [[buffer(6)]],
                                              constant uint &in_features [[buffer(7)]],
                                              constant uint &out_features [[buffer(8)]],
                                              constant uint &groups_per_row [[buffer(9)]],
                                              constant uint &has_bias [[buffer(10)]],
                                              uint gid [[threadgroup_position_in_grid]],
                                              ushort lane [[thread_index_in_simdgroup]],
                                              ushort simdgroup_id [[simdgroup_index_in_threadgroup]]) {
    const uint out_tile = 4;
    const uint group_size = 64;
    const uint simdgroup_count = 8;
    const uint first_out_col = gid * out_tile;
    if (batch_size != 4 || first_out_col >= out_features) {
        return;
    }

    const uint pair_offset = ((uint)lane) << 1;
    threadgroup float partial_sums[16][8];
    float sums[16];
    for (uint index = 0; index < 16; index++) {
        sums[index] = 0.0f;
    }

    for (uint group_offset = (uint)simdgroup_id; group_offset < groups_per_row;
         group_offset += simdgroup_count) {
        const uint in_col0 = group_offset * group_size + pair_offset;
        const uint in_col1 = in_col0 + 1;
        float input0[4];
        float input1[4];
        for (uint row = 0; row < 4; row++) {
            input0[row] = input[row * in_features + in_col0];
            input1[row] = input[row * in_features + in_col1];
        }

        for (uint out_offset = 0; out_offset < out_tile; out_offset++) {
            const uint out_col = first_out_col + out_offset;
            if (out_col < out_features) {
                const uint group = out_col * groups_per_row + group_offset;
                const float scale = qscales[group];
                const float offset = qbiases[group];
                const uchar packed = qweight[(out_col * in_features + in_col0) >> 1];
                const float code0 = float((uint)(packed & 0x0f));
                const float code1 = float((uint)(packed >> 4));
                const float scaled0 = code0 * scale + offset;
                const float scaled1 = code1 * scale + offset;
                for (uint row = 0; row < 4; row++) {
                    sums[out_offset * 4 + row] += input0[row] * scaled0 + input1[row] * scaled1;
                }
            }
        }
    }

    for (uint index = 0; index < 16; index++) {
        const float reduced = simd_sum(sums[index]);
        if (lane == 0) {
            partial_sums[index][simdgroup_id] = reduced;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup_id == 0) {
        for (uint index = 0; index < 16; index++) {
            sums[index] = lane < simdgroup_count ? partial_sums[index][lane] : 0.0f;
            sums[index] = simd_sum(sums[index]);
        }
    }

    if (simdgroup_id == 0 && lane == 0) {
        for (uint out_offset = 0; out_offset < out_tile; out_offset++) {
            const uint out_col = first_out_col + out_offset;
            if (out_col < out_features) {
                const float dense_bias = has_bias != 0 ? bias[out_col] : 0.0f;
                for (uint row = 0; row < 4; row++) {
                    output[row * out_features + out_col] = sums[out_offset * 4 + row] + dense_bias;
                }
            }
        }
    }
}

kernel void is_linear_q4_f32_mma_group64(device const float *input [[buffer(0)]],
                                         device const uchar *qweight [[buffer(1)]],
                                         device const float *qscales [[buffer(2)]],
                                         device const float *qbiases [[buffer(3)]],
                                         device const float *bias [[buffer(4)]],
                                         device float *output [[buffer(5)]],
                                         constant uint &batch_size [[buffer(6)]],
                                         constant uint &in_features [[buffer(7)]],
                                         constant uint &out_features [[buffer(8)]],
                                         constant uint &groups_per_row [[buffer(9)]],
                                         constant uint &has_bias [[buffer(10)]],
                                         uint gid [[threadgroup_position_in_grid]],
                                         ushort lane [[thread_index_in_simdgroup]],
                                         ushort simdgroup_id [[simdgroup_index_in_threadgroup]]) {
    const uint out_tile = 8;
    const uint group_size = 64;
    const uint out_tile_count = (out_features + out_tile - 1) / out_tile;
    const uint group_count = batch_size * out_tile_count;
    if (gid >= group_count) {
        return;
    }

    const uint row = gid / out_tile_count;
    const uint first_out_col = (gid - row * out_tile_count) * out_tile;
    const uint out_col = first_out_col + (uint)simdgroup_id;
    if (out_col >= out_features) {
        return;
    }

    float sum = 0.0f;
    const uint pair_offset = ((uint)lane) << 1;
    for (uint group_offset = 0; group_offset < groups_per_row; group_offset++) {
        const uint in_col0 = group_offset * group_size + pair_offset;
        const uint in_col1 = in_col0 + 1;
        const float input0 = input[row * in_features + in_col0];
        const float input1 = input[row * in_features + in_col1];
        const uint group = out_col * groups_per_row + group_offset;
        const float scale = qscales[group];
        const float offset = qbiases[group];
        const uchar packed = qweight[(out_col * in_features + in_col0) >> 1];
        const float value0 = float((uint)(packed & 0x0f)) * scale + offset;
        const float value1 = float((uint)(packed >> 4)) * scale + offset;
        sum = fma(input0, value0, fma(input1, value1, sum));
    }

    sum = simd_sum(sum);
    if (lane == 0) {
        output[row * out_features + out_col] = sum + (has_bias != 0 ? bias[out_col] : 0.0f);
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
