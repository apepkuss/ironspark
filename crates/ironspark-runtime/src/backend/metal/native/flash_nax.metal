#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

namespace ironspark_flash_nax {

#define IS_NAX_FRAGMENT_ROWS 16
#define IS_NAX_FRAGMENT_COLS 16
#define IS_NAX_ELEMENTS_PER_FRAGMENT 8
#define IS_NAX_THREAD_ROWS 2
#define IS_NAX_THREAD_COLS 4
#define IS_NAX_THREAD_ROW_JUMP 8
#define IS_NAX_UNROLL _Pragma("clang loop unroll(full)")

constant bool is_flash_aligned [[function_constant(700)]];

template <typename T>
using Fragment = metal::vec<T, IS_NAX_ELEMENTS_PER_FRAGMENT>;

inline short2 fragment_coord() {
    const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
    const short quad = lane >> 2;
    const short row = (quad & 4) | ((lane >> 1) & 3);
    const short col = ((quad & 2) | (lane & 1)) * 4;
    return short2(col, row);
}

inline void load_half_fragment_unchecked(thread Fragment<half> &destination,
                                         device const half *source,
                                         int row_stride,
                                         int row_offset,
                                         int col_offset) {
    const short2 coord = fragment_coord();
    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_THREAD_ROWS; ++i) {
        const int row = row_offset + int(coord.y) + i * IS_NAX_THREAD_ROW_JUMP;
        IS_NAX_UNROLL
        for (short j = 0; j < IS_NAX_THREAD_COLS; ++j) {
            const int col = col_offset + int(coord.x) + j;
            destination[i * IS_NAX_THREAD_COLS + j] = source[row * row_stride + col];
        }
    }
}

inline void load_half_fragment_rows(thread Fragment<half> &destination,
                                    device const half *source,
                                    int row_stride,
                                    int row_limit,
                                    int row_offset,
                                    int col_offset) {
    const short2 coord = fragment_coord();
    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_THREAD_ROWS; ++i) {
        const int row = row_offset + int(coord.y) + i * IS_NAX_THREAD_ROW_JUMP;
        if (row < row_limit) {
            IS_NAX_UNROLL
            for (short j = 0; j < IS_NAX_THREAD_COLS; ++j) {
                const int col = col_offset + int(coord.x) + j;
                destination[i * IS_NAX_THREAD_COLS + j] = source[row * row_stride + col];
            }
        } else {
            IS_NAX_UNROLL
            for (short j = 0; j < IS_NAX_THREAD_COLS; ++j) {
                destination[i * IS_NAX_THREAD_COLS + j] = half(0.0f);
            }
        }
    }
}

inline void store_float_fragment(const thread Fragment<float> &source,
                                 device float *destination,
                                 int row_stride,
                                 int row_limit,
                                 int row_offset,
                                 int col_offset) {
    const short2 coord = fragment_coord();
    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_THREAD_ROWS; ++i) {
        const int row = row_offset + int(coord.y) + i * IS_NAX_THREAD_ROW_JUMP;
        if (!is_flash_aligned && row >= row_limit) {
            continue;
        }
        IS_NAX_UNROLL
        for (short j = 0; j < IS_NAX_THREAD_COLS; ++j) {
            const int col = col_offset + int(coord.x) + j;
            destination[row * row_stride + col] = source[i * IS_NAX_THREAD_COLS + j];
        }
    }
}

inline void row_reduce_max(const thread Fragment<float> &values_fragment,
                           thread float *values) {
    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_THREAD_ROWS; ++i) {
        float reduced = max(max(values_fragment[i * IS_NAX_THREAD_COLS],
                                values_fragment[i * IS_NAX_THREAD_COLS + 1]),
                            max(values_fragment[i * IS_NAX_THREAD_COLS + 2],
                                values_fragment[i * IS_NAX_THREAD_COLS + 3]));
        reduced = max(reduced, simd_shuffle_xor(reduced, ushort(1)));
        reduced = max(reduced, simd_shuffle_xor(reduced, ushort(8)));
        values[i] = max(values[i], reduced);
    }
}

inline void row_reduce_sum(const thread Fragment<float> &values_fragment,
                           thread float *values) {
    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_THREAD_ROWS; ++i) {
        float reduced = values_fragment[i * IS_NAX_THREAD_COLS] +
                        values_fragment[i * IS_NAX_THREAD_COLS + 1] +
                        values_fragment[i * IS_NAX_THREAD_COLS + 2] +
                        values_fragment[i * IS_NAX_THREAD_COLS + 3];
        reduced += simd_shuffle_xor(reduced, ushort(1));
        reduced += simd_shuffle_xor(reduced, ushort(8));
        values[i] += reduced;
    }
}

inline void row_multiply(thread Fragment<float> &values_fragment,
                         const thread float *values) {
    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_THREAD_ROWS; ++i) {
        IS_NAX_UNROLL
        for (short j = 0; j < IS_NAX_THREAD_COLS; ++j) {
            values_fragment[i * IS_NAX_THREAD_COLS + j] *= values[i];
        }
    }
}

inline void row_multiply_half(thread Fragment<half> &values_fragment,
                              const thread float *values) {
    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_THREAD_ROWS; ++i) {
        const half scale = half(values[i]);
        IS_NAX_UNROLL
        for (short j = 0; j < IS_NAX_THREAD_COLS; ++j) {
            values_fragment[i * IS_NAX_THREAD_COLS + j] *= scale;
        }
    }
}

inline void row_exp2_subtract(thread Fragment<float> &values_fragment,
                              const thread float *values) {
    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_THREAD_ROWS; ++i) {
        IS_NAX_UNROLL
        for (short j = 0; j < IS_NAX_THREAD_COLS; ++j) {
            values_fragment[i * IS_NAX_THREAD_COLS + j] =
                fast::exp2(values_fragment[i * IS_NAX_THREAD_COLS + j] - values[i]);
        }
    }
}

inline void mma_qk_transposed(thread Fragment<half> &output_0,
                              thread Fragment<half> &output_1,
                              const thread Fragment<half> &query,
                              const thread Fragment<half> &key_0,
                              const thread Fragment<half> &key_1) {
    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        false,
        true,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<descriptor, metal::execution_simdgroup> operation;
    auto left = operation
                    .template get_left_input_cooperative_tensor<half, half, half>();
    auto right = operation
                     .template get_right_input_cooperative_tensor<half, half, half>();
    auto destination = operation.template get_destination_cooperative_tensor<
        decltype(left),
        decltype(right),
        half>();

    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_ELEMENTS_PER_FRAGMENT; ++i) {
        left[i] = query[i];
        right[i] = key_0[i];
        right[IS_NAX_ELEMENTS_PER_FRAGMENT + i] = key_1[i];
        destination[i] = output_0[i];
        destination[IS_NAX_ELEMENTS_PER_FRAGMENT + i] = output_1[i];
    }
    operation.run(left, right, destination);
    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_ELEMENTS_PER_FRAGMENT; ++i) {
        output_0[i] = destination[i];
        output_1[i] = destination[IS_NAX_ELEMENTS_PER_FRAGMENT + i];
    }
}

inline void mma_probability_value(thread Fragment<half> &output_0,
                                  thread Fragment<half> &output_1,
                                  const thread Fragment<float> &probability,
                                  const thread Fragment<half> &value_0,
                                  const thread Fragment<half> &value_1) {
    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        false,
        false,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<descriptor, metal::execution_simdgroup> operation;
    auto left = operation
                    .template get_left_input_cooperative_tensor<half, half, half>();
    auto right = operation
                     .template get_right_input_cooperative_tensor<half, half, half>();
    auto destination = operation.template get_destination_cooperative_tensor<
        decltype(left),
        decltype(right),
        half>();

    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_ELEMENTS_PER_FRAGMENT; ++i) {
        left[i] = half(probability[i]);
        right[i] = value_0[i];
        right[IS_NAX_ELEMENTS_PER_FRAGMENT + i] = value_1[i];
        destination[i] = output_0[i];
        destination[IS_NAX_ELEMENTS_PER_FRAGMENT + i] = output_1[i];
    }
    operation.run(left, right, destination);
    IS_NAX_UNROLL
    for (short i = 0; i < IS_NAX_ELEMENTS_PER_FRAGMENT; ++i) {
        output_0[i] = destination[i];
        output_1[i] = destination[IS_NAX_ELEMENTS_PER_FRAGMENT + i];
    }
}

} // namespace ironspark_flash_nax

kernel void is_causal_attention_f16_gqa_flash_d256(
    device const half *q [[buffer(0)]],
    device const half *k [[buffer(1)]],
    device const half *v [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &seq_len [[buffer(4)]],
    constant uint &num_heads [[buffer(5)]],
    constant uint &num_kv_heads [[buffer(6)]],
    constant uint &head_dim [[buffer(7)]],
    uint query_block_head [[threadgroup_position_in_grid]],
    ushort simdgroup_id [[simdgroup_index_in_threadgroup]]) {
    using namespace ironspark_flash_nax;

    constexpr int Q_TILE = 64;
    constexpr int K_TILE = 32;
    constexpr int D = 256;
    constexpr int QUERY_ROWS_PER_SIMDGROUP = 16;
    constexpr int D_FRAGMENTS = D / IS_NAX_FRAGMENT_COLS;
    constexpr float LOG2_E = 1.44269504089f;

    const uint query_blocks = (seq_len + Q_TILE - 1) / Q_TILE;
    const uint group_count = query_blocks * num_heads;
    if (query_block_head >= group_count || head_dim != D ||
        num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0) {
        return;
    }

    const uint head = query_block_head % num_heads;
    const uint query_block = query_block_head / num_heads;
    const uint kv_head = head * num_kv_heads / num_heads;
    const int query_start = int(query_block) * Q_TILE +
                            int(simdgroup_id) * QUERY_ROWS_PER_SIMDGROUP;
    const int query_row_stride = D;
    const int kv_row_stride = D;
    const int output_row_stride = int(num_heads) * D;
    const int maximum_query =
        min(int(seq_len) - 1, int(query_block + 1) * Q_TILE - 1);
    const int key_tile_count = (maximum_query + K_TILE) / K_TILE;
    const float scale_log2 = rsqrt(float(D)) * LOG2_E;

    device const half *query_head = q + int(head) * int(seq_len) * D;
    device const half *key_head = k + int(kv_head) * int(seq_len) * D;
    device const half *value_head = v + int(kv_head) * int(seq_len) * D;
    device float *output_head = output + int(head) * D;

    Fragment<half> output_fragments[D_FRAGMENTS];
    IS_NAX_UNROLL
    for (short frag = 0; frag < D_FRAGMENTS; ++frag) {
        output_fragments[frag] = Fragment<half>(0.0h);
    }
    float maximum[IS_NAX_THREAD_ROWS] = {-INFINITY, -INFINITY};
    float denominator[IS_NAX_THREAD_ROWS] = {0.0f, 0.0f};
    const short2 coord = fragment_coord();

    for (int key_tile = 0; key_tile < key_tile_count; ++key_tile) {
        const int key_start = key_tile * K_TILE;
        Fragment<half> score_fragments_f16[2] = {
            Fragment<half>(0.0h), Fragment<half>(0.0h)};

        IS_NAX_UNROLL
        for (short dimension_fragment = 0;
             dimension_fragment < D_FRAGMENTS;
             ++dimension_fragment) {
            const int dimension = int(dimension_fragment) * IS_NAX_FRAGMENT_COLS;
            Fragment<half> query_fragment;
            Fragment<half> key_fragment_0;
            Fragment<half> key_fragment_1;
            if (is_flash_aligned) {
                load_half_fragment_unchecked(query_fragment,
                                             query_head,
                                             query_row_stride,
                                             query_start,
                                             dimension);
                load_half_fragment_unchecked(key_fragment_0,
                                             key_head,
                                             kv_row_stride,
                                             key_start,
                                             dimension);
                load_half_fragment_unchecked(key_fragment_1,
                                             key_head,
                                             kv_row_stride,
                                             key_start + IS_NAX_FRAGMENT_ROWS,
                                             dimension);
            } else {
                load_half_fragment_rows(query_fragment,
                                        query_head,
                                        query_row_stride,
                                        int(seq_len),
                                        query_start,
                                        dimension);
                load_half_fragment_rows(key_fragment_0,
                                        key_head,
                                        kv_row_stride,
                                        int(seq_len),
                                        key_start,
                                        dimension);
                load_half_fragment_rows(key_fragment_1,
                                        key_head,
                                        kv_row_stride,
                                        int(seq_len),
                                        key_start + IS_NAX_FRAGMENT_ROWS,
                                        dimension);
            }
            mma_qk_transposed(score_fragments_f16[0],
                              score_fragments_f16[1],
                              query_fragment,
                              key_fragment_0,
                              key_fragment_1);
        }

        Fragment<float> score_fragments[2];
        IS_NAX_UNROLL
        for (short key_fragment = 0; key_fragment < 2; ++key_fragment) {
            IS_NAX_UNROLL
            for (short element = 0; element < IS_NAX_ELEMENTS_PER_FRAGMENT; ++element) {
                score_fragments[key_fragment][element] =
                    float(score_fragments_f16[key_fragment][element]);
            }
        }

        const bool requires_causal_mask = key_start + K_TILE > query_start;
        IS_NAX_UNROLL
        for (short key_fragment = 0; key_fragment < 2; ++key_fragment) {
            IS_NAX_UNROLL
            for (short i = 0; i < IS_NAX_THREAD_ROWS; ++i) {
                if (requires_causal_mask) {
                    const int query_position =
                        query_start + int(coord.y) + i * IS_NAX_THREAD_ROW_JUMP;
                    IS_NAX_UNROLL
                    for (short j = 0; j < IS_NAX_THREAD_COLS; ++j) {
                        const int key_position = key_start +
                                                 int(key_fragment) * IS_NAX_FRAGMENT_COLS +
                                                 int(coord.x) + j;
                        const short element = i * IS_NAX_THREAD_COLS + j;
                        const bool within_sequence =
                            is_flash_aligned ||
                            (query_position < int(seq_len) && key_position < int(seq_len));
                        score_fragments[key_fragment][element] =
                            within_sequence && key_position <= query_position
                                ? score_fragments[key_fragment][element] * scale_log2
                                : -INFINITY;
                    }
                } else {
                    IS_NAX_UNROLL
                    for (short j = 0; j < IS_NAX_THREAD_COLS; ++j) {
                        const short element = i * IS_NAX_THREAD_COLS + j;
                        score_fragments[key_fragment][element] *= scale_log2;
                    }
                }
            }
        }

        float next_maximum[IS_NAX_THREAD_ROWS] = {maximum[0], maximum[1]};
        row_reduce_max(score_fragments[0], next_maximum);
        row_reduce_max(score_fragments[1], next_maximum);
        row_exp2_subtract(score_fragments[0], next_maximum);
        row_exp2_subtract(score_fragments[1], next_maximum);

        float previous_scale[IS_NAX_THREAD_ROWS];
        IS_NAX_UNROLL
        for (short i = 0; i < IS_NAX_THREAD_ROWS; ++i) {
            previous_scale[i] = denominator[i] == 0.0f
                                    ? 0.0f
                                    : fast::exp2(maximum[i] - next_maximum[i]);
            maximum[i] = next_maximum[i];
            denominator[i] *= previous_scale[i];
        }
        row_reduce_sum(score_fragments[0], denominator);
        row_reduce_sum(score_fragments[1], denominator);
        IS_NAX_UNROLL
        for (short frag = 0; frag < D_FRAGMENTS; ++frag) {
            row_multiply_half(output_fragments[frag], previous_scale);
        }

        IS_NAX_UNROLL
        for (short dimension_fragment = 0;
             dimension_fragment < D_FRAGMENTS;
             dimension_fragment += 2) {
            const int dimension = int(dimension_fragment) * IS_NAX_FRAGMENT_COLS;
            IS_NAX_UNROLL
            for (short key_fragment = 0; key_fragment < 2; ++key_fragment) {
                Fragment<half> value_fragment_0;
                Fragment<half> value_fragment_1;
                if (is_flash_aligned) {
                    load_half_fragment_unchecked(
                        value_fragment_0,
                        value_head,
                        kv_row_stride,
                        key_start + int(key_fragment) * IS_NAX_FRAGMENT_ROWS,
                        dimension);
                    load_half_fragment_unchecked(
                        value_fragment_1,
                        value_head,
                        kv_row_stride,
                        key_start + int(key_fragment) * IS_NAX_FRAGMENT_ROWS,
                        dimension + IS_NAX_FRAGMENT_COLS);
                } else {
                    load_half_fragment_rows(
                        value_fragment_0,
                        value_head,
                        kv_row_stride,
                        int(seq_len),
                        key_start + int(key_fragment) * IS_NAX_FRAGMENT_ROWS,
                        dimension);
                    load_half_fragment_rows(
                        value_fragment_1,
                        value_head,
                        kv_row_stride,
                        int(seq_len),
                        key_start + int(key_fragment) * IS_NAX_FRAGMENT_ROWS,
                        dimension + IS_NAX_FRAGMENT_COLS);
                }
                mma_probability_value(
                    output_fragments[dimension_fragment],
                    output_fragments[dimension_fragment + 1],
                    score_fragments[key_fragment],
                    value_fragment_0,
                    value_fragment_1);
            }
        }
    }

    float reciprocal[IS_NAX_THREAD_ROWS] = {
        1.0f / denominator[0], 1.0f / denominator[1]};
    IS_NAX_UNROLL
    for (short frag = 0; frag < D_FRAGMENTS; ++frag) {
        row_multiply_half(output_fragments[frag], reciprocal);
        Fragment<float> output_fragment_f32;
        IS_NAX_UNROLL
        for (short element = 0; element < IS_NAX_ELEMENTS_PER_FRAGMENT; ++element) {
            output_fragment_f32[element] = float(output_fragments[frag][element]);
        }
        store_float_fragment(output_fragment_f32,
                             output_head,
                             output_row_stride,
                             int(seq_len),
                             query_start,
                             int(frag) * IS_NAX_FRAGMENT_COLS);
    }
}

#undef IS_NAX_FRAGMENT_ROWS
#undef IS_NAX_FRAGMENT_COLS
#undef IS_NAX_ELEMENTS_PER_FRAGMENT
#undef IS_NAX_THREAD_ROWS
#undef IS_NAX_THREAD_COLS
#undef IS_NAX_THREAD_ROW_JUMP
#undef IS_NAX_UNROLL
