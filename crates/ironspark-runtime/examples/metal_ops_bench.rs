#![cfg(feature = "metal")]

use ironspark_runtime::backend::metal::{
    CausalAttentionF32Dispatch, DecodeAttentionF32Dispatch, LinearF32Dispatch, LinearQ4F32Dispatch,
    MetalRuntime, RopeF32Dispatch,
};
use ironspark_runtime::bench::{run_benchmark, BenchCase, BenchConfig, WorkloadEstimate};
use ironspark_runtime::quant::Q4AffineMatrix;
use ironspark_runtime::Result;

const SMOKE_CONFIG: BenchConfig = BenchConfig::new(5, 50);
const QWEN_Q4_CONFIG: BenchConfig = BenchConfig::new(1, 3);
const QWEN35_HIDDEN_SIZE: usize = 2560;
const QWEN35_INTERMEDIATE_SIZE: usize = 9216;
const QWEN35_ATTENTION_HEADS: usize = 16;
const QWEN35_KV_HEADS: usize = 4;
const QWEN35_HEAD_DIM: usize = 256;
const QWEN35_ROTARY_DIM: usize = 64;
const QWEN35_Q4_GROUP_SIZE: usize = 64;
const QWEN_PREFILL_TOKENS: usize = 4;
const QWEN_DECODE_KV_LEN: usize = 128;

const QWEN_Q4_PROFILES: &[Q4BenchmarkProfile] = &[
    Q4BenchmarkProfile {
        mode: "qwen_decode_attn_micro",
        batch_size: 1,
        in_features: QWEN35_HIDDEN_SIZE,
        out_features: QWEN35_HIDDEN_SIZE,
        group_size: QWEN35_Q4_GROUP_SIZE,
    },
    Q4BenchmarkProfile {
        mode: "qwen_decode_mlp_up_micro",
        batch_size: 1,
        in_features: QWEN35_HIDDEN_SIZE,
        out_features: QWEN35_INTERMEDIATE_SIZE,
        group_size: QWEN35_Q4_GROUP_SIZE,
    },
    Q4BenchmarkProfile {
        mode: "qwen_decode_mlp_down_micro",
        batch_size: 1,
        in_features: QWEN35_INTERMEDIATE_SIZE,
        out_features: QWEN35_HIDDEN_SIZE,
        group_size: QWEN35_Q4_GROUP_SIZE,
    },
    Q4BenchmarkProfile {
        mode: "qwen_prefill4_attn_micro",
        batch_size: QWEN_PREFILL_TOKENS,
        in_features: QWEN35_HIDDEN_SIZE,
        out_features: QWEN35_HIDDEN_SIZE,
        group_size: QWEN35_Q4_GROUP_SIZE,
    },
    Q4BenchmarkProfile {
        mode: "qwen_prefill4_mlp_up_micro",
        batch_size: QWEN_PREFILL_TOKENS,
        in_features: QWEN35_HIDDEN_SIZE,
        out_features: QWEN35_INTERMEDIATE_SIZE,
        group_size: QWEN35_Q4_GROUP_SIZE,
    },
    Q4BenchmarkProfile {
        mode: "qwen_prefill4_mlp_down_micro",
        batch_size: QWEN_PREFILL_TOKENS,
        in_features: QWEN35_INTERMEDIATE_SIZE,
        out_features: QWEN35_HIDDEN_SIZE,
        group_size: QWEN35_Q4_GROUP_SIZE,
    },
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Q4BenchmarkProfile {
    mode: &'static str,
    batch_size: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
}

impl Q4BenchmarkProfile {
    fn shape(self) -> String {
        format!(
            "[{},{}]xq4[{},{}],g={}",
            self.batch_size, self.in_features, self.out_features, self.in_features, self.group_size
        )
    }
}

fn main() -> Result<()> {
    let runtime = MetalRuntime::new()?;

    bench_rms_norm(&runtime)?;
    bench_linear(&runtime)?;
    bench_attention_ops(&runtime)?;
    bench_qwen_q4_profiles(&runtime)?;

    Ok(())
}

fn bench_rms_norm(runtime: &MetalRuntime) -> Result<()> {
    let rows = 64;
    let hidden = 1024;
    let element_count = rows * hidden;
    let input_values = patterned_values(element_count, 0.03125);
    let weight_values = patterned_values(hidden, 0.01);
    let shape = format!("[{rows},{hidden}]");
    let workload = rms_norm_workload(rows, hidden);

    let input_tensor = runtime.tensor_from_f32_slice([rows, hidden], &input_values)?;
    let weight_tensor = runtime.tensor_from_f32_slice([hidden], &weight_values)?;
    let high_level = run_benchmark(
        BenchCase::new("rms_norm_f32", "high_level", shape.clone()),
        SMOKE_CONFIG,
        workload,
        || {
            let output = runtime.rms_norm_f32(&input_tensor, &weight_tensor, 1.0e-5)?;
            std::hint::black_box(output);
            Ok(())
        },
    )?;
    println!("{}", high_level.to_line());

    let input = runtime.buffer_from_f32_slice(&input_values)?;
    let weight = runtime.buffer_from_f32_slice(&weight_values)?;
    let output = runtime.alloc_buffer(element_count * std::mem::size_of::<f32>())?;
    let micro = run_benchmark(
        BenchCase::new("rms_norm_f32", "micro", shape),
        SMOKE_CONFIG,
        workload,
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_rms_norm_f32(&input, &weight, &output, rows, hidden, 1.0e-5)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    println!("{}", micro.to_line());

    Ok(())
}

fn bench_linear(runtime: &MetalRuntime) -> Result<()> {
    let batch_size = 16;
    let in_features = 256;
    let out_features = 256;
    let input_count = batch_size * in_features;
    let weight_count = out_features * in_features;
    let output_count = batch_size * out_features;
    let input_values = patterned_values(input_count, 0.015625);
    let weight_values = patterned_values(weight_count, 0.0078125);
    let bias_values = patterned_values(out_features, 0.005);
    let shape = format!("[{batch_size},{in_features}]x[{out_features},{in_features}]");
    let workload = linear_workload(batch_size, in_features, out_features);
    let q4_group_size = 64;
    let q4_values = patterned_q4_values(weight_count);
    let q4_groups = out_features * (in_features / q4_group_size);
    let q4_scales = patterned_values(q4_groups, 0.0005);
    let q4_biases = patterned_values(q4_groups, 0.01);
    let q4_weight = Q4AffineMatrix::from_unpacked(
        [out_features, in_features],
        q4_group_size,
        &q4_values,
        &q4_scales,
        &q4_biases,
    )?;
    let q4_metal_weight = runtime.upload_q4_affine(&q4_weight)?;

    let input_tensor = runtime.tensor_from_f32_slice([batch_size, in_features], &input_values)?;
    let weight_tensor =
        runtime.tensor_from_f32_slice([out_features, in_features], &weight_values)?;
    let bias_tensor = runtime.tensor_from_f32_slice([out_features], &bias_values)?;
    let high_level = run_benchmark(
        BenchCase::new("linear_f32", "high_level", shape.clone()),
        SMOKE_CONFIG,
        workload,
        || {
            let output = runtime.linear_f32(&input_tensor, &weight_tensor, Some(&bias_tensor))?;
            std::hint::black_box(output);
            Ok(())
        },
    )?;
    println!("{}", high_level.to_line());

    let input = runtime.buffer_from_f32_slice(&input_values)?;
    let weight = runtime.buffer_from_f32_slice(&weight_values)?;
    let bias = runtime.buffer_from_f32_slice(&bias_values)?;
    let output = runtime.alloc_buffer(output_count * std::mem::size_of::<f32>())?;
    let dispatch = LinearF32Dispatch {
        batch_size,
        in_features,
        out_features,
    };
    let micro = run_benchmark(
        BenchCase::new("linear_f32", "micro", shape),
        SMOKE_CONFIG,
        workload,
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_linear_f32(&input, &weight, Some(&bias), &output, dispatch)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    println!("{}", micro.to_line());

    let q4_reference = run_benchmark(
        BenchCase::new(
            "linear_q4",
            "reference",
            format!(
                "[{batch_size},{in_features}]xq4[{out_features},{in_features}],g={q4_group_size}"
            ),
        ),
        SMOKE_CONFIG,
        linear_q4_workload(batch_size, in_features, out_features, q4_group_size),
        || {
            let output =
                runtime.linear_q4_reference(&input_tensor, &q4_weight, Some(&bias_tensor))?;
            std::hint::black_box(output);
            Ok(())
        },
    )?;
    println!("{}", q4_reference.to_line());

    let q4_shape =
        format!("[{batch_size},{in_features}]xq4[{out_features},{in_features}],g={q4_group_size}");
    let q4_fused_high_level = run_benchmark(
        BenchCase::new("linear_q4", "fused_high_level", q4_shape.clone()),
        SMOKE_CONFIG,
        linear_q4_workload(batch_size, in_features, out_features, q4_group_size),
        || {
            let output =
                runtime.linear_q4_fused(&input_tensor, &q4_metal_weight, Some(&bias_tensor))?;
            std::hint::black_box(output);
            Ok(())
        },
    )?;
    println!("{}", q4_fused_high_level.to_line());

    let q4_output = runtime.alloc_buffer(output_count * std::mem::size_of::<f32>())?;
    let q4_dispatch = LinearQ4F32Dispatch {
        batch_size,
        in_features,
        out_features,
        group_size: q4_group_size,
        groups_per_row: in_features / q4_group_size,
    };
    let q4_fused_micro = run_benchmark(
        BenchCase::new("linear_q4", "fused_micro", q4_shape),
        SMOKE_CONFIG,
        linear_q4_workload(batch_size, in_features, out_features, q4_group_size),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_linear_q4_f32(
                &input,
                &q4_metal_weight,
                Some(&bias),
                &q4_output,
                q4_dispatch,
            )?;
            commands.commit_and_wait()?;
            std::hint::black_box(&q4_output);
            Ok(())
        },
    )?;
    println!("{}", q4_fused_micro.to_line());

    Ok(())
}

fn bench_attention_ops(runtime: &MetalRuntime) -> Result<()> {
    bench_rope_micro(runtime)?;
    bench_causal_attention_micro(runtime)?;
    bench_decode_attention_micro(runtime)?;
    bench_decode_attention_cached_micro(runtime)
}

fn bench_rope_micro(runtime: &MetalRuntime) -> Result<()> {
    let rows = QWEN_PREFILL_TOKENS * QWEN35_ATTENTION_HEADS;
    let element_count = rows * QWEN35_HEAD_DIM;
    let input_values = patterned_values(element_count, 0.00390625);
    let input = runtime.buffer_from_f32_slice(&input_values)?;
    let output = runtime.alloc_buffer(element_count * std::mem::size_of::<f32>())?;
    let dispatch = RopeF32Dispatch {
        seq_len: QWEN_PREFILL_TOKENS,
        num_heads: QWEN35_ATTENTION_HEADS,
        head_dim: QWEN35_HEAD_DIM,
        rotary_dim: QWEN35_ROTARY_DIM,
        theta: 10_000_000.0,
    };
    let result = run_benchmark(
        BenchCase::new(
            "rope_f32",
            "qwen_prefill4_micro",
            format!("[{rows},{}],rotary={}", QWEN35_HEAD_DIM, QWEN35_ROTARY_DIM),
        ),
        SMOKE_CONFIG,
        rope_workload(
            QWEN_PREFILL_TOKENS,
            QWEN35_ATTENTION_HEADS,
            QWEN35_HEAD_DIM,
            QWEN35_ROTARY_DIM,
        ),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_rope_f32(&input, &output, dispatch, 0)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    println!("{}", result.to_line());
    Ok(())
}

fn bench_causal_attention_micro(runtime: &MetalRuntime) -> Result<()> {
    let q_count = QWEN_PREFILL_TOKENS * QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let kv_count = QWEN_PREFILL_TOKENS * QWEN35_KV_HEADS * QWEN35_HEAD_DIM;
    let q_values = patterned_values(q_count, 0.00390625);
    let k_values = patterned_values(kv_count, 0.004);
    let v_values = patterned_values(kv_count, 0.0045);
    let q = runtime.buffer_from_f32_slice(&q_values)?;
    let k = runtime.buffer_from_f32_slice(&k_values)?;
    let v = runtime.buffer_from_f32_slice(&v_values)?;
    let output = runtime.alloc_buffer(q_count * std::mem::size_of::<f32>())?;
    let dispatch = CausalAttentionF32Dispatch {
        seq_len: QWEN_PREFILL_TOKENS,
        num_heads: QWEN35_ATTENTION_HEADS,
        num_kv_heads: QWEN35_KV_HEADS,
        head_dim: QWEN35_HEAD_DIM,
    };
    let result = run_benchmark(
        BenchCase::new(
            "causal_attention_f32",
            "qwen_prefill4_micro",
            format!(
                "seq={} heads={} kv_heads={} head_dim={}",
                QWEN_PREFILL_TOKENS, QWEN35_ATTENTION_HEADS, QWEN35_KV_HEADS, QWEN35_HEAD_DIM
            ),
        ),
        SMOKE_CONFIG,
        causal_attention_workload(
            QWEN_PREFILL_TOKENS,
            QWEN35_ATTENTION_HEADS,
            QWEN35_KV_HEADS,
            QWEN35_HEAD_DIM,
        ),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_causal_attention_f32(&q, &k, &v, &output, dispatch)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    println!("{}", result.to_line());
    Ok(())
}

fn bench_decode_attention_micro(runtime: &MetalRuntime) -> Result<()> {
    let q_count = QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let kv_count = QWEN_DECODE_KV_LEN * QWEN35_KV_HEADS * QWEN35_HEAD_DIM;
    let q_values = patterned_values(q_count, 0.00390625);
    let k_values = patterned_values(kv_count, 0.004);
    let v_values = patterned_values(kv_count, 0.0045);
    let q = runtime.buffer_from_f32_slice(&q_values)?;
    let k = runtime.buffer_from_f32_slice(&k_values)?;
    let v = runtime.buffer_from_f32_slice(&v_values)?;
    let output = runtime.alloc_buffer(q_count * std::mem::size_of::<f32>())?;
    let dispatch = DecodeAttentionF32Dispatch {
        kv_len: QWEN_DECODE_KV_LEN,
        num_heads: QWEN35_ATTENTION_HEADS,
        num_kv_heads: QWEN35_KV_HEADS,
        head_dim: QWEN35_HEAD_DIM,
    };
    let result = run_benchmark(
        BenchCase::new(
            "decode_attention_f32",
            "qwen_decode128_micro",
            format!(
                "kv={} heads={} kv_heads={} head_dim={}",
                QWEN_DECODE_KV_LEN, QWEN35_ATTENTION_HEADS, QWEN35_KV_HEADS, QWEN35_HEAD_DIM
            ),
        ),
        SMOKE_CONFIG,
        decode_attention_workload(
            QWEN_DECODE_KV_LEN,
            QWEN35_ATTENTION_HEADS,
            QWEN35_KV_HEADS,
            QWEN35_HEAD_DIM,
        ),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_decode_attention_f32(&q, &k, &v, &output, dispatch)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    println!("{}", result.to_line());
    Ok(())
}

fn bench_decode_attention_cached_micro(runtime: &MetalRuntime) -> Result<()> {
    let q_count = QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let kv_rows = QWEN_DECODE_KV_LEN * QWEN35_KV_HEADS;
    let kv_count = kv_rows * QWEN35_HEAD_DIM;
    let q_values = patterned_values(q_count, 0.00390625);
    let k_values = patterned_values(kv_count, 0.004);
    let v_values = patterned_values(kv_count, 0.0045);
    let q = runtime.tensor_from_f32_slice([QWEN35_ATTENTION_HEADS, QWEN35_HEAD_DIM], &q_values)?;
    let k = runtime.tensor_from_f32_slice([kv_rows, QWEN35_HEAD_DIM], &k_values)?;
    let v = runtime.tensor_from_f32_slice([kv_rows, QWEN35_HEAD_DIM], &v_values)?;
    let mut cache =
        runtime.alloc_f32_kv_cache(QWEN_DECODE_KV_LEN, QWEN35_KV_HEADS, QWEN35_HEAD_DIM)?;
    runtime.append_f32_kv_cache(&mut cache, &k, &v)?;
    let result = run_benchmark(
        BenchCase::new(
            "decode_attention_f32",
            "qwen_decode128_cached",
            format!(
                "kv={} heads={} kv_heads={} head_dim={}",
                QWEN_DECODE_KV_LEN, QWEN35_ATTENTION_HEADS, QWEN35_KV_HEADS, QWEN35_HEAD_DIM
            ),
        ),
        SMOKE_CONFIG,
        decode_attention_workload(
            QWEN_DECODE_KV_LEN,
            QWEN35_ATTENTION_HEADS,
            QWEN35_KV_HEADS,
            QWEN35_HEAD_DIM,
        ),
        || {
            let output = runtime.decode_attention_f32_cached(&q, &cache, QWEN35_ATTENTION_HEADS)?;
            std::hint::black_box(output);
            Ok(())
        },
    )?;
    println!("{}", result.to_line());
    Ok(())
}

fn bench_qwen_q4_profiles(runtime: &MetalRuntime) -> Result<()> {
    for profile in QWEN_Q4_PROFILES {
        bench_qwen_q4_profile(runtime, *profile)?;
    }
    Ok(())
}

fn bench_qwen_q4_profile(runtime: &MetalRuntime, profile: Q4BenchmarkProfile) -> Result<()> {
    let input_count = profile.batch_size * profile.in_features;
    let weight_count = profile.out_features * profile.in_features;
    let output_count = profile.batch_size * profile.out_features;
    let input_values = patterned_values(input_count, 0.0078125);
    let q4_values = patterned_q4_values(weight_count);
    let q4_groups = profile.out_features * (profile.in_features / profile.group_size);
    let q4_scales = patterned_values(q4_groups, 0.0005);
    let q4_biases = patterned_values(q4_groups, 0.01);
    let bias_values = patterned_values(profile.out_features, 0.005);
    let q4_weight = Q4AffineMatrix::from_unpacked(
        [profile.out_features, profile.in_features],
        profile.group_size,
        &q4_values,
        &q4_scales,
        &q4_biases,
    )?;
    let q4_metal_weight = runtime.upload_q4_affine(&q4_weight)?;
    let input = runtime.buffer_from_f32_slice(&input_values)?;
    let bias = runtime.buffer_from_f32_slice(&bias_values)?;
    let output = runtime.alloc_buffer(output_count * std::mem::size_of::<f32>())?;
    let dispatch = LinearQ4F32Dispatch {
        batch_size: profile.batch_size,
        in_features: profile.in_features,
        out_features: profile.out_features,
        group_size: profile.group_size,
        groups_per_row: profile.in_features / profile.group_size,
    };
    let result = run_benchmark(
        BenchCase::new("linear_q4", profile.mode, profile.shape()),
        QWEN_Q4_CONFIG,
        linear_q4_workload(
            profile.batch_size,
            profile.in_features,
            profile.out_features,
            profile.group_size,
        ),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_linear_q4_f32(
                &input,
                &q4_metal_weight,
                Some(&bias),
                &output,
                dispatch,
            )?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    println!("{}", result.to_line());

    Ok(())
}

fn rms_norm_workload(rows: usize, hidden: usize) -> WorkloadEstimate {
    let elements = rows * hidden;
    let bytes = elements * std::mem::size_of::<f32>() * 4;
    let flops = elements * 5;
    WorkloadEstimate::new()
        .with_bytes_per_iter(bytes as u64)
        .with_flops_per_iter(flops as u64)
}

fn linear_workload(batch_size: usize, in_features: usize, out_features: usize) -> WorkloadEstimate {
    let macs = batch_size * in_features * out_features;
    let output_elements = batch_size * out_features;
    let bytes = ((macs * 2) + output_elements + output_elements) * std::mem::size_of::<f32>();
    let flops = macs * 2;
    WorkloadEstimate::new()
        .with_bytes_per_iter(bytes as u64)
        .with_flops_per_iter(flops as u64)
}

fn linear_q4_workload(
    batch_size: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
) -> WorkloadEstimate {
    let macs = batch_size * in_features * out_features;
    let groups = out_features * (in_features / group_size);
    let input_bytes = batch_size * in_features * std::mem::size_of::<f32>();
    let packed_weight_bytes = (out_features * in_features).div_ceil(2);
    let q4_metadata_bytes = groups * std::mem::size_of::<f32>() * 2;
    let bias_bytes = out_features * std::mem::size_of::<f32>();
    let output_bytes = batch_size * out_features * std::mem::size_of::<f32>();
    WorkloadEstimate::new()
        .with_bytes_per_iter(
            (input_bytes + packed_weight_bytes + q4_metadata_bytes + bias_bytes + output_bytes)
                as u64,
        )
        .with_flops_per_iter((macs * 2) as u64)
}

fn rope_workload(
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
) -> WorkloadEstimate {
    let elements = seq_len * num_heads * head_dim;
    let rotated_pairs = seq_len * num_heads * (rotary_dim / 2);
    let bytes = elements * std::mem::size_of::<f32>() * 2;
    let flops = rotated_pairs * 8;
    WorkloadEstimate::new()
        .with_bytes_per_iter(bytes as u64)
        .with_flops_per_iter(flops as u64)
}

fn causal_attention_workload(
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> WorkloadEstimate {
    let q_elements = seq_len * num_heads * head_dim;
    let kv_elements = seq_len * num_kv_heads * head_dim;
    let score_count = num_heads * seq_len * (seq_len + 1) / 2;
    let bytes = (q_elements + (kv_elements * 2) + q_elements) * std::mem::size_of::<f32>();
    let flops = score_count * head_dim * 4;
    WorkloadEstimate::new()
        .with_bytes_per_iter(bytes as u64)
        .with_flops_per_iter(flops as u64)
}

fn decode_attention_workload(
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> WorkloadEstimate {
    let q_elements = num_heads * head_dim;
    let kv_elements = kv_len * num_kv_heads * head_dim;
    let bytes = (q_elements + (kv_elements * 2) + q_elements) * std::mem::size_of::<f32>();
    let flops = num_heads * kv_len * head_dim * 4;
    WorkloadEstimate::new()
        .with_bytes_per_iter(bytes as u64)
        .with_flops_per_iter(flops as u64)
}

fn patterned_values(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let centered = (index % 23) as f32 - 11.0;
            centered * scale
        })
        .collect()
}

fn patterned_q4_values(len: usize) -> Vec<u8> {
    (0..len).map(|index| (index % 16) as u8).collect()
}
