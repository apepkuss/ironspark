//! Native Metal FFI declarations.

use std::ffi::{c_char, c_float, c_int};

#[repr(C)]
pub(crate) struct IsMetalRuntime {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct IsMetalBuffer {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct IsMetalCommandBatch {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub(crate) fn is_metal_runtime_create(
        source: *const c_char,
        source_len: usize,
        out_runtime: *mut *mut IsMetalRuntime,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_runtime_destroy(runtime: *mut IsMetalRuntime);

    pub(crate) fn is_metal_buffer_alloc(
        runtime: *mut IsMetalRuntime,
        byte_len: usize,
        out_buffer: *mut *mut IsMetalBuffer,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_buffer_from_bytes(
        runtime: *mut IsMetalRuntime,
        bytes: *const std::ffi::c_void,
        byte_len: usize,
        out_buffer: *mut *mut IsMetalBuffer,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_buffer_destroy(buffer: *mut IsMetalBuffer);

    pub(crate) fn is_metal_buffer_write(
        buffer: *mut IsMetalBuffer,
        offset: usize,
        bytes: *const std::ffi::c_void,
        byte_len: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_buffer_read(
        buffer: *mut IsMetalBuffer,
        offset: usize,
        bytes: *mut std::ffi::c_void,
        byte_len: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_begin(
        runtime: *mut IsMetalRuntime,
        out_batch: *mut *mut IsMetalCommandBatch,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_scale_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        count: usize,
        scale: c_float,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_f32_to_f16(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        count: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_f32_to_f16_head_major(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_rms_norm_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        weight: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        rows: usize,
        hidden: usize,
        epsilon: c_float,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_silu_mul_f32(
        batch: *mut IsMetalCommandBatch,
        gate: *mut IsMetalBuffer,
        up: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        count: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_silu_mul_split_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        features: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_sigmoid_mul_f32(
        batch: *mut IsMetalCommandBatch,
        gate: *mut IsMetalBuffer,
        value: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        count: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_depthwise_causal_conv1d_silu_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        weight: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        seq_len: usize,
        channels: usize,
        kernel_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_attention_decode_conv1d_silu_f32(
        batch: *mut IsMetalCommandBatch,
        current: *mut IsMetalBuffer,
        history: *mut IsMetalBuffer,
        weight: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        channels: usize,
        kernel_dim: usize,
        history_len: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_split_qkv_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        seq_len: usize,
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_add_f32(
        batch: *mut IsMetalCommandBatch,
        left: *mut IsMetalBuffer,
        right: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        count: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_split_q_gate_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        q: *mut IsMetalBuffer,
        gate: *mut IsMetalBuffer,
        batch_size: usize,
        num_heads: usize,
        head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_split_full_attention_qkv_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        seq_len: usize,
        q_features: usize,
        k_features: usize,
        v_features: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_split_linear_attention_projections_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        qkv: *mut IsMetalBuffer,
        z: *mut IsMetalBuffer,
        a: *mut IsMetalBuffer,
        b: *mut IsMetalBuffer,
        seq_len: usize,
        qkv_features: usize,
        z_features: usize,
        a_features: usize,
        b_features: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_gated_delta_f32(
        batch: *mut IsMetalCommandBatch,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        a: *mut IsMetalBuffer,
        b: *mut IsMetalBuffer,
        a_log: *mut IsMetalBuffer,
        dt_bias: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        seq_len: usize,
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_gated_delta_with_state_f32(
        batch: *mut IsMetalCommandBatch,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        a: *mut IsMetalBuffer,
        b: *mut IsMetalBuffer,
        a_log: *mut IsMetalBuffer,
        dt_bias: *mut IsMetalBuffer,
        state: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        seq_len: usize,
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_gated_delta_params_f32(
        batch: *mut IsMetalCommandBatch,
        a: *mut IsMetalBuffer,
        b: *mut IsMetalBuffer,
        a_log: *mut IsMetalBuffer,
        dt_bias: *mut IsMetalBuffer,
        decay: *mut IsMetalBuffer,
        beta: *mut IsMetalBuffer,
        seq_len: usize,
        num_value_heads: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_gated_delta_with_state_precomputed_f32(
        batch: *mut IsMetalCommandBatch,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        decay: *mut IsMetalBuffer,
        beta: *mut IsMetalBuffer,
        state: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        seq_len: usize,
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_gated_delta_step_f32(
        batch: *mut IsMetalCommandBatch,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        a: *mut IsMetalBuffer,
        b: *mut IsMetalBuffer,
        a_log: *mut IsMetalBuffer,
        dt_bias: *mut IsMetalBuffer,
        state: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_rope_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: c_float,
        position_offset: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_qk_rms_norm_rope_f32(
        batch: *mut IsMetalCommandBatch,
        q_input: *mut IsMetalBuffer,
        k_input: *mut IsMetalBuffer,
        q_weight: *mut IsMetalBuffer,
        k_weight: *mut IsMetalBuffer,
        q_output: *mut IsMetalBuffer,
        k_output: *mut IsMetalBuffer,
        seq_len: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: c_float,
        epsilon: c_float,
        position_offset: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_qk_rms_norm_rope_f32_f16(
        batch: *mut IsMetalCommandBatch,
        q_input: *mut IsMetalBuffer,
        k_input: *mut IsMetalBuffer,
        q_weight: *mut IsMetalBuffer,
        k_weight: *mut IsMetalBuffer,
        q_output: *mut IsMetalBuffer,
        k_output: *mut IsMetalBuffer,
        q_output_f16: *mut IsMetalBuffer,
        k_output_f16: *mut IsMetalBuffer,
        seq_len: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: c_float,
        epsilon: c_float,
        position_offset: usize,
        f16_head_major: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_copy_f32(
        batch: *mut IsMetalCommandBatch,
        source: *mut IsMetalBuffer,
        destination: *mut IsMetalBuffer,
        source_element_offset: usize,
        destination_element_offset: usize,
        count: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_causal_attention_f32(
        batch: *mut IsMetalCommandBatch,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_causal_attention_f16_f32(
        batch: *mut IsMetalCommandBatch,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_causal_attention_f16_native_f32(
        batch: *mut IsMetalCommandBatch,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_causal_attention_f16_flash_f32(
        batch: *mut IsMetalCommandBatch,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_decode_attention_f32(
        batch: *mut IsMetalCommandBatch,
        q: *mut IsMetalBuffer,
        k: *mut IsMetalBuffer,
        v: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        weight: *mut IsMetalBuffer,
        bias: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        out_features: usize,
        has_bias: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        qweight: *mut IsMetalBuffer,
        qscales: *mut IsMetalBuffer,
        qbiases: *mut IsMetalBuffer,
        bias: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        groups_per_row: usize,
        has_bias: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f16_cache_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        weight: *mut IsMetalBuffer,
        bias: *mut IsMetalBuffer,
        residual: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        out_features: usize,
        has_bias: c_int,
        has_residual: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f16_mps_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        weight: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        out_features: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_f16_mps_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        weight: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        out_features: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f32_qmv_fast(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        qweight: *mut IsMetalBuffer,
        qscales: *mut IsMetalBuffer,
        qbiases: *mut IsMetalBuffer,
        bias: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        out_features: usize,
        groups_per_row: usize,
        has_bias: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f32_qmv_fast_residual(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        qweight: *mut IsMetalBuffer,
        qscales: *mut IsMetalBuffer,
        qbiases: *mut IsMetalBuffer,
        residual: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        out_features: usize,
        groups_per_row: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f32_qmv_fast_b4(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        qweight: *mut IsMetalBuffer,
        qscales: *mut IsMetalBuffer,
        qbiases: *mut IsMetalBuffer,
        bias: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        in_features: usize,
        out_features: usize,
        groups_per_row: usize,
        has_bias: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f32_qmv_fast_b2(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        qweight: *mut IsMetalBuffer,
        qscales: *mut IsMetalBuffer,
        qbiases: *mut IsMetalBuffer,
        bias: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        in_features: usize,
        out_features: usize,
        groups_per_row: usize,
        has_bias: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f32_qmv_fast_splitk(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        qweight: *mut IsMetalBuffer,
        qscales: *mut IsMetalBuffer,
        qbiases: *mut IsMetalBuffer,
        partial_output: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        out_features: usize,
        groups_per_row: usize,
        split_count: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f32_qmv_fast_splitk_reduce(
        batch: *mut IsMetalCommandBatch,
        partial_output: *mut IsMetalBuffer,
        bias: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        out_features: usize,
        split_count: usize,
        has_bias: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_q4_input_group_sums_f32(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        group_sums: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        groups_per_row: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f32_tiled_group64(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        qweight: *mut IsMetalBuffer,
        qscales: *mut IsMetalBuffer,
        qbiases: *mut IsMetalBuffer,
        bias: *mut IsMetalBuffer,
        input_group_sums: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        out_features: usize,
        groups_per_row: usize,
        has_bias: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_linear_q4_f32_mma_group64(
        batch: *mut IsMetalCommandBatch,
        input: *mut IsMetalBuffer,
        qweight: *mut IsMetalBuffer,
        qscales: *mut IsMetalBuffer,
        qbiases: *mut IsMetalBuffer,
        bias: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        batch_size: usize,
        in_features: usize,
        out_features: usize,
        groups_per_row: usize,
        has_bias: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_encode_embedding_q4_f32(
        batch: *mut IsMetalCommandBatch,
        token_ids: *mut IsMetalBuffer,
        qweight: *mut IsMetalBuffer,
        qscales: *mut IsMetalBuffer,
        qbiases: *mut IsMetalBuffer,
        output: *mut IsMetalBuffer,
        token_count: usize,
        vocab_size: usize,
        hidden_size: usize,
        group_size: usize,
        groups_per_row: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_commit_and_wait(
        batch: *mut IsMetalCommandBatch,
        error: *mut c_char,
        error_len: usize,
    ) -> c_int;

    pub(crate) fn is_metal_command_batch_destroy(batch: *mut IsMetalCommandBatch);
}
