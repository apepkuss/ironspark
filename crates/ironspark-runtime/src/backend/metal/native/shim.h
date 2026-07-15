#ifndef IRONSPARK_RUNTIME_METAL_SHIM_H
#define IRONSPARK_RUNTIME_METAL_SHIM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct IsMetalRuntime IsMetalRuntime;
typedef struct IsMetalBuffer IsMetalBuffer;
typedef struct IsMetalCommandBatch IsMetalCommandBatch;

int is_metal_runtime_create(const char *source,
                            size_t source_len,
                            IsMetalRuntime **out_runtime,
                            char *error,
                            size_t error_len);

void is_metal_runtime_destroy(IsMetalRuntime *runtime);

int is_metal_buffer_alloc(IsMetalRuntime *runtime,
                          size_t byte_len,
                          IsMetalBuffer **out_buffer,
                          char *error,
                          size_t error_len);

int is_metal_buffer_from_bytes(IsMetalRuntime *runtime,
                               const void *bytes,
                               size_t byte_len,
                               IsMetalBuffer **out_buffer,
                               char *error,
                               size_t error_len);

void is_metal_buffer_destroy(IsMetalBuffer *buffer);

int is_metal_buffer_write(IsMetalBuffer *buffer,
                          size_t offset,
                          const void *bytes,
                          size_t byte_len,
                          char *error,
                          size_t error_len);

int is_metal_buffer_read(IsMetalBuffer *buffer,
                         size_t offset,
                         void *bytes,
                         size_t byte_len,
                         char *error,
                         size_t error_len);

int is_metal_command_batch_begin(IsMetalRuntime *runtime,
                                 IsMetalCommandBatch **out_batch,
                                 char *error,
                                 size_t error_len);

int is_metal_command_batch_encode_scale_f32(IsMetalCommandBatch *batch,
                                            IsMetalBuffer *input,
                                            IsMetalBuffer *output,
                                            size_t count,
                                            float scale,
                                            char *error,
                                            size_t error_len);

int is_metal_command_batch_encode_f32_to_f16(IsMetalCommandBatch *batch,
                                             IsMetalBuffer *input,
                                             IsMetalBuffer *output,
                                             size_t count,
                                             char *error,
                                             size_t error_len);

int is_metal_command_batch_encode_f32_to_f16_head_major(IsMetalCommandBatch *batch,
                                                        IsMetalBuffer *input,
                                                        IsMetalBuffer *output,
                                                        size_t seq_len,
                                                        size_t num_heads,
                                                        size_t head_dim,
                                                        char *error,
                                                        size_t error_len);

int is_metal_command_batch_encode_rms_norm_f32(IsMetalCommandBatch *batch,
                                               IsMetalBuffer *input,
                                               IsMetalBuffer *weight,
                                               IsMetalBuffer *output,
                                               size_t rows,
                                               size_t hidden,
                                               float epsilon,
                                               char *error,
                                               size_t error_len);

int is_metal_command_batch_encode_silu_mul_f32(IsMetalCommandBatch *batch,
                                               IsMetalBuffer *gate,
                                               IsMetalBuffer *up,
                                               IsMetalBuffer *output,
                                               size_t count,
                                               char *error,
                                               size_t error_len);

int is_metal_command_batch_encode_silu_mul_split_f32(IsMetalCommandBatch *batch,
                                                     IsMetalBuffer *input,
                                                     IsMetalBuffer *output,
                                                     size_t batch_size,
                                                     size_t features,
                                                     char *error,
                                                     size_t error_len);

int is_metal_command_batch_encode_sigmoid_mul_f32(IsMetalCommandBatch *batch,
                                                  IsMetalBuffer *gate,
                                                  IsMetalBuffer *value,
                                                  IsMetalBuffer *output,
                                                  size_t count,
                                                  char *error,
                                                  size_t error_len);

int is_metal_command_batch_encode_depthwise_causal_conv1d_silu_f32(IsMetalCommandBatch *batch,
                                                                   IsMetalBuffer *input,
                                                                   IsMetalBuffer *weight,
                                                                   IsMetalBuffer *output,
                                                                   size_t seq_len,
                                                                   size_t channels,
                                                                   size_t kernel_dim,
                                                                   char *error,
                                                                   size_t error_len);

int is_metal_command_batch_encode_linear_attention_decode_conv1d_silu_f32(IsMetalCommandBatch *batch,
                                                                          IsMetalBuffer *current,
                                                                          IsMetalBuffer *history,
                                                                          IsMetalBuffer *weight,
                                                                          IsMetalBuffer *output,
                                                                          size_t channels,
                                                                          size_t kernel_dim,
                                                                          size_t history_len,
                                                                          char *error,
                                                                          size_t error_len);

int is_metal_command_batch_encode_split_qkv_f32(IsMetalCommandBatch *batch,
                                                IsMetalBuffer *input,
                                                IsMetalBuffer *q,
                                                IsMetalBuffer *k,
                                                IsMetalBuffer *v,
                                                size_t seq_len,
                                                size_t num_key_heads,
                                                size_t num_value_heads,
                                                size_t key_head_dim,
                                                size_t value_head_dim,
                                                char *error,
                                                size_t error_len);

int is_metal_command_batch_encode_add_f32(IsMetalCommandBatch *batch,
                                          IsMetalBuffer *left,
                                          IsMetalBuffer *right,
                                          IsMetalBuffer *output,
                                          size_t count,
                                          char *error,
                                          size_t error_len);

int is_metal_command_batch_encode_split_q_gate_f32(IsMetalCommandBatch *batch,
                                                   IsMetalBuffer *input,
                                                   IsMetalBuffer *q,
                                                   IsMetalBuffer *gate,
                                                   size_t batch_size,
                                                   size_t num_heads,
                                                   size_t head_dim,
                                                   char *error,
                                                   size_t error_len);

int is_metal_command_batch_encode_split_full_attention_qkv_f32(IsMetalCommandBatch *batch,
                                                               IsMetalBuffer *input,
                                                               IsMetalBuffer *q,
                                                               IsMetalBuffer *k,
                                                               IsMetalBuffer *v,
                                                               size_t seq_len,
                                                               size_t q_features,
                                                               size_t k_features,
                                                               size_t v_features,
                                                               char *error,
                                                               size_t error_len);

int is_metal_command_batch_encode_split_linear_attention_projections_f32(IsMetalCommandBatch *batch,
                                                                         IsMetalBuffer *input,
                                                                         IsMetalBuffer *qkv,
                                                                         IsMetalBuffer *z,
                                                                         IsMetalBuffer *a,
                                                                         IsMetalBuffer *b,
                                                                         size_t seq_len,
                                                                         size_t qkv_features,
                                                                         size_t z_features,
                                                                         size_t a_features,
                                                                         size_t b_features,
                                                                         char *error,
                                                                         size_t error_len);

int is_metal_command_batch_encode_gated_delta_f32(IsMetalCommandBatch *batch,
                                                  IsMetalBuffer *q,
                                                  IsMetalBuffer *k,
                                                  IsMetalBuffer *v,
                                                  IsMetalBuffer *a,
                                                  IsMetalBuffer *b,
                                                  IsMetalBuffer *a_log,
                                                  IsMetalBuffer *dt_bias,
                                                  IsMetalBuffer *output,
                                                  size_t seq_len,
                                                  size_t num_key_heads,
                                                  size_t num_value_heads,
                                                  size_t key_head_dim,
                                                  size_t value_head_dim,
                                                  char *error,
                                                  size_t error_len);

int is_metal_command_batch_encode_gated_delta_with_state_f32(IsMetalCommandBatch *batch,
                                                             IsMetalBuffer *q,
                                                             IsMetalBuffer *k,
                                                             IsMetalBuffer *v,
                                                             IsMetalBuffer *a,
                                                             IsMetalBuffer *b,
                                                             IsMetalBuffer *a_log,
                                                             IsMetalBuffer *dt_bias,
                                                             IsMetalBuffer *state,
                                                             IsMetalBuffer *output,
                                                             size_t seq_len,
                                                             size_t num_key_heads,
                                                             size_t num_value_heads,
                                                             size_t key_head_dim,
                                                             size_t value_head_dim,
                                                             char *error,
                                                             size_t error_len);

int is_metal_command_batch_encode_gated_delta_params_f32(IsMetalCommandBatch *batch,
                                                         IsMetalBuffer *a,
                                                         IsMetalBuffer *b,
                                                         IsMetalBuffer *a_log,
                                                         IsMetalBuffer *dt_bias,
                                                         IsMetalBuffer *decay,
                                                         IsMetalBuffer *beta,
                                                         size_t seq_len,
                                                         size_t num_value_heads,
                                                         char *error,
                                                         size_t error_len);

int is_metal_command_batch_encode_gated_delta_with_state_precomputed_f32(IsMetalCommandBatch *batch,
                                                                         IsMetalBuffer *q,
                                                                         IsMetalBuffer *k,
                                                                         IsMetalBuffer *v,
                                                                         IsMetalBuffer *decay,
                                                                         IsMetalBuffer *beta,
                                                                         IsMetalBuffer *state,
                                                                         IsMetalBuffer *output,
                                                                         size_t seq_len,
                                                                         size_t num_key_heads,
                                                                         size_t num_value_heads,
                                                                         size_t key_head_dim,
                                                                         size_t value_head_dim,
                                                                         char *error,
                                                                         size_t error_len);

int is_metal_command_batch_encode_gated_delta_step_f32(IsMetalCommandBatch *batch,
                                                       IsMetalBuffer *q,
                                                       IsMetalBuffer *k,
                                                       IsMetalBuffer *v,
                                                       IsMetalBuffer *a,
                                                       IsMetalBuffer *b,
                                                       IsMetalBuffer *a_log,
                                                       IsMetalBuffer *dt_bias,
                                                       IsMetalBuffer *state,
                                                       IsMetalBuffer *output,
                                                       size_t num_key_heads,
                                                       size_t num_value_heads,
                                                       size_t key_head_dim,
                                                       size_t value_head_dim,
                                                       char *error,
                                                       size_t error_len);

int is_metal_command_batch_encode_rope_f32(IsMetalCommandBatch *batch,
                                           IsMetalBuffer *input,
                                           IsMetalBuffer *output,
                                           size_t seq_len,
                                           size_t num_heads,
                                           size_t head_dim,
                                           size_t rotary_dim,
                                           float theta,
                                           size_t position_offset,
                                           char *error,
                                           size_t error_len);

int is_metal_command_batch_encode_qk_rms_norm_rope_f32(IsMetalCommandBatch *batch,
                                                       IsMetalBuffer *q_input,
                                                       IsMetalBuffer *k_input,
                                                       IsMetalBuffer *q_weight,
                                                       IsMetalBuffer *k_weight,
                                                       IsMetalBuffer *q_output,
                                                       IsMetalBuffer *k_output,
                                                       size_t seq_len,
                                                       size_t num_attention_heads,
                                                       size_t num_key_value_heads,
                                                       size_t head_dim,
                                                       size_t rotary_dim,
                                                       float theta,
                                                       float epsilon,
                                                       size_t position_offset,
                                                       char *error,
                                                       size_t error_len);

int is_metal_command_batch_encode_qk_rms_norm_rope_f32_f16(IsMetalCommandBatch *batch,
                                                           IsMetalBuffer *q_input,
                                                           IsMetalBuffer *k_input,
                                                           IsMetalBuffer *q_weight,
                                                           IsMetalBuffer *k_weight,
                                                           IsMetalBuffer *q_output,
                                                           IsMetalBuffer *k_output,
                                                           IsMetalBuffer *q_output_f16,
                                                           IsMetalBuffer *k_output_f16,
                                                           size_t seq_len,
                                                           size_t num_attention_heads,
                                                           size_t num_key_value_heads,
                                                           size_t head_dim,
                                                           size_t rotary_dim,
                                                           float theta,
                                                           float epsilon,
                                                           size_t position_offset,
                                                           int f16_head_major,
                                                           char *error,
                                                           size_t error_len);

int is_metal_command_batch_encode_copy_f32(IsMetalCommandBatch *batch,
                                           IsMetalBuffer *source,
                                           IsMetalBuffer *destination,
                                           size_t source_element_offset,
                                           size_t destination_element_offset,
                                           size_t count,
                                           char *error,
                                           size_t error_len);

int is_metal_command_batch_encode_causal_attention_f32(IsMetalCommandBatch *batch,
                                                       IsMetalBuffer *q,
                                                       IsMetalBuffer *k,
                                                       IsMetalBuffer *v,
                                                       IsMetalBuffer *output,
                                                       size_t seq_len,
                                                       size_t num_heads,
                                                       size_t num_kv_heads,
                                                       size_t head_dim,
                                                       char *error,
                                                       size_t error_len);

int is_metal_command_batch_encode_causal_attention_f16_f32(IsMetalCommandBatch *batch,
                                                           IsMetalBuffer *q,
                                                           IsMetalBuffer *k,
                                                           IsMetalBuffer *v,
                                                           IsMetalBuffer *output,
                                                           size_t seq_len,
                                                           size_t num_heads,
                                                           size_t num_kv_heads,
                                                           size_t head_dim,
                                                           char *error,
                                                           size_t error_len);

int is_metal_command_batch_encode_causal_attention_f16_native_f32(IsMetalCommandBatch *batch,
                                                                  IsMetalBuffer *q,
                                                                  IsMetalBuffer *k,
                                                                  IsMetalBuffer *v,
                                                                  IsMetalBuffer *output,
                                                                  size_t seq_len,
                                                                  size_t num_heads,
                                                                  size_t num_kv_heads,
                                                                  size_t head_dim,
                                                                  char *error,
                                                                  size_t error_len);

int is_metal_command_batch_encode_causal_attention_f16_flash_f32(IsMetalCommandBatch *batch,
                                                                 IsMetalBuffer *q,
                                                                 IsMetalBuffer *k,
                                                                 IsMetalBuffer *v,
                                                                 IsMetalBuffer *output,
                                                                 size_t seq_len,
                                                                 size_t num_heads,
                                                                 size_t num_kv_heads,
                                                                 size_t head_dim,
                                                                 char *error,
                                                                 size_t error_len);

int is_metal_command_batch_encode_decode_attention_f32(IsMetalCommandBatch *batch,
                                                       IsMetalBuffer *q,
                                                       IsMetalBuffer *k,
                                                       IsMetalBuffer *v,
                                                       IsMetalBuffer *output,
                                                       size_t kv_len,
                                                       size_t num_heads,
                                                       size_t num_kv_heads,
                                                       size_t head_dim,
                                                       char *error,
                                                       size_t error_len);

int is_metal_command_batch_encode_linear_f32(IsMetalCommandBatch *batch,
                                             IsMetalBuffer *input,
                                             IsMetalBuffer *weight,
                                             IsMetalBuffer *bias,
                                             IsMetalBuffer *output,
                                             size_t batch_size,
                                             size_t in_features,
                                             size_t out_features,
                                             int has_bias,
                                             char *error,
                                             size_t error_len);

int is_metal_command_batch_encode_linear_q4_f32(IsMetalCommandBatch *batch,
                                                IsMetalBuffer *input,
                                                IsMetalBuffer *qweight,
                                                IsMetalBuffer *qscales,
                                                IsMetalBuffer *qbiases,
                                                IsMetalBuffer *bias,
                                                IsMetalBuffer *output,
                                                size_t batch_size,
                                                size_t in_features,
                                                size_t out_features,
                                                size_t group_size,
                                                size_t groups_per_row,
                                                int has_bias,
                                                char *error,
                                                size_t error_len);

int is_metal_command_batch_encode_linear_q4_f16_cache_f32(IsMetalCommandBatch *batch,
                                                          IsMetalBuffer *input,
                                                          IsMetalBuffer *weight,
                                                          IsMetalBuffer *bias,
                                                          IsMetalBuffer *residual,
                                                          IsMetalBuffer *output,
                                                          size_t batch_size,
                                                          size_t in_features,
                                                          size_t out_features,
                                                          int has_bias,
                                                          int has_residual,
                                                          char *error,
                                                          size_t error_len);

int is_metal_command_batch_encode_linear_q4_f16_mps_f32(IsMetalCommandBatch *batch,
                                                        IsMetalBuffer *input,
                                                        IsMetalBuffer *weight,
                                                        IsMetalBuffer *output,
                                                        size_t batch_size,
                                                        size_t in_features,
                                                        size_t out_features,
                                                        char *error,
                                                        size_t error_len);

int is_metal_command_batch_encode_linear_f16_mps_f32(IsMetalCommandBatch *batch,
                                                     IsMetalBuffer *input,
                                                     IsMetalBuffer *weight,
                                                     IsMetalBuffer *output,
                                                     size_t batch_size,
                                                     size_t in_features,
                                                     size_t out_features,
                                                     char *error,
                                                     size_t error_len);

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast(IsMetalCommandBatch *batch,
                                                         IsMetalBuffer *input,
                                                         IsMetalBuffer *qweight,
                                                         IsMetalBuffer *qscales,
                                                         IsMetalBuffer *qbiases,
                                                         IsMetalBuffer *bias,
                                                         IsMetalBuffer *output,
                                                         size_t batch_size,
                                                         size_t in_features,
                                                         size_t out_features,
                                                         size_t groups_per_row,
                                                         int has_bias,
                                                         char *error,
                                                         size_t error_len);

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast_residual(IsMetalCommandBatch *batch,
                                                                  IsMetalBuffer *input,
                                                                  IsMetalBuffer *qweight,
                                                                  IsMetalBuffer *qscales,
                                                                  IsMetalBuffer *qbiases,
                                                                  IsMetalBuffer *residual,
                                                                  IsMetalBuffer *output,
                                                                  size_t batch_size,
                                                                  size_t in_features,
                                                                  size_t out_features,
                                                                  size_t groups_per_row,
                                                                  char *error,
                                                                  size_t error_len);

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast_b4(IsMetalCommandBatch *batch,
                                                            IsMetalBuffer *input,
                                                            IsMetalBuffer *qweight,
                                                            IsMetalBuffer *qscales,
                                                            IsMetalBuffer *qbiases,
                                                            IsMetalBuffer *bias,
                                                            IsMetalBuffer *output,
                                                            size_t in_features,
                                                            size_t out_features,
                                                            size_t groups_per_row,
                                                            int has_bias,
                                                            char *error,
                                                            size_t error_len);

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast_b2(IsMetalCommandBatch *batch,
                                                            IsMetalBuffer *input,
                                                            IsMetalBuffer *qweight,
                                                            IsMetalBuffer *qscales,
                                                            IsMetalBuffer *qbiases,
                                                            IsMetalBuffer *bias,
                                                            IsMetalBuffer *output,
                                                            size_t in_features,
                                                            size_t out_features,
                                                            size_t groups_per_row,
                                                            int has_bias,
                                                            char *error,
                                                            size_t error_len);

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast_splitk(IsMetalCommandBatch *batch,
                                                                IsMetalBuffer *input,
                                                                IsMetalBuffer *qweight,
                                                                IsMetalBuffer *qscales,
                                                                IsMetalBuffer *qbiases,
                                                                IsMetalBuffer *partial_output,
                                                                size_t batch_size,
                                                                size_t in_features,
                                                                size_t out_features,
                                                                size_t groups_per_row,
                                                                size_t split_count,
                                                                char *error,
                                                                size_t error_len);

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast_splitk_reduce(IsMetalCommandBatch *batch,
                                                                       IsMetalBuffer *partial_output,
                                                                       IsMetalBuffer *bias,
                                                                       IsMetalBuffer *output,
                                                                       size_t batch_size,
                                                                       size_t out_features,
                                                                       size_t split_count,
                                                                       int has_bias,
                                                                       char *error,
                                                                       size_t error_len);

int is_metal_command_batch_encode_q4_input_group_sums_f32(IsMetalCommandBatch *batch,
                                                          IsMetalBuffer *input,
                                                          IsMetalBuffer *group_sums,
                                                          size_t batch_size,
                                                          size_t in_features,
                                                          size_t groups_per_row,
                                                          char *error,
                                                          size_t error_len);

int is_metal_command_batch_encode_linear_q4_f32_tiled_group64(IsMetalCommandBatch *batch,
                                                              IsMetalBuffer *input,
                                                              IsMetalBuffer *qweight,
                                                              IsMetalBuffer *qscales,
                                                              IsMetalBuffer *qbiases,
                                                              IsMetalBuffer *bias,
                                                              IsMetalBuffer *input_group_sums,
                                                              IsMetalBuffer *output,
                                                              size_t batch_size,
                                                              size_t in_features,
                                                              size_t out_features,
                                                              size_t groups_per_row,
                                                              int has_bias,
                                                              char *error,
                                                              size_t error_len);

int is_metal_command_batch_encode_linear_q4_f32_mma_group64(IsMetalCommandBatch *batch,
                                                            IsMetalBuffer *input,
                                                            IsMetalBuffer *qweight,
                                                            IsMetalBuffer *qscales,
                                                            IsMetalBuffer *qbiases,
                                                            IsMetalBuffer *bias,
                                                            IsMetalBuffer *output,
                                                            size_t batch_size,
                                                            size_t in_features,
                                                            size_t out_features,
                                                            size_t groups_per_row,
                                                            int has_bias,
                                                            char *error,
                                                            size_t error_len);

int is_metal_command_batch_encode_embedding_q4_f32(IsMetalCommandBatch *batch,
                                                   IsMetalBuffer *token_ids,
                                                   IsMetalBuffer *qweight,
                                                   IsMetalBuffer *qscales,
                                                   IsMetalBuffer *qbiases,
                                                   IsMetalBuffer *output,
                                                   size_t token_count,
                                                   size_t vocab_size,
                                                   size_t hidden_size,
                                                   size_t group_size,
                                                   size_t groups_per_row,
                                                   char *error,
                                                   size_t error_len);

int is_metal_command_batch_commit_and_wait(IsMetalCommandBatch *batch,
                                           char *error,
                                           size_t error_len);

void is_metal_command_batch_destroy(IsMetalCommandBatch *batch);

int is_metal_scale_f32(IsMetalRuntime *runtime,
                       const float *input,
                       float *output,
                       size_t count,
                       float scale,
                       char *error,
                       size_t error_len);

#ifdef __cplusplus
}
#endif

#endif
