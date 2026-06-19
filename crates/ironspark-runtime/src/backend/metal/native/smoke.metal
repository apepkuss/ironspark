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

kernel void is_rms_norm_f32(device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant uint &rows [[buffer(3)]],
                            constant uint &hidden [[buffer(4)]],
                            constant float &epsilon [[buffer(5)]],
                            uint row [[thread_position_in_grid]]) {
    if (row >= rows) {
        return;
    }

    const uint base = row * hidden;
    float sum_squares = 0.0f;
    for (uint col = 0; col < hidden; ++col) {
        const float value = input[base + col];
        sum_squares += value * value;
    }

    const float scale = rsqrt((sum_squares / float(hidden)) + epsilon);
    for (uint col = 0; col < hidden; ++col) {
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
                             uint gid [[thread_position_in_grid]]) {
    const uint output_count = batch_size * out_features;
    if (gid >= output_count) {
        return;
    }

    const uint row = gid / out_features;
    const uint out_col = gid - (row * out_features);
    float sum = has_bias != 0 ? bias[out_col] : 0.0f;
    for (uint in_col = 0; in_col < in_features; ++in_col) {
        const uint weight_index = out_col * in_features + in_col;
        const uchar packed = qweight[weight_index >> 1];
        const uint code = (weight_index & 1) == 0 ? (uint)(packed & 0x0f) : (uint)(packed >> 4);
        const uint group = out_col * groups_per_row + in_col / group_size;
        const float dequantized = float(code) * qscales[group] + qbiases[group];
        sum += input[row * in_features + in_col] * dequantized;
    }
    output[gid] = sum;
}
