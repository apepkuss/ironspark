use std::env;

use ironspark_bench::{
    causal_attention_workload, decode_attention_workload, dense_operator_bench_usage,
    elementwise_workload, patterned_values, rms_norm_workload, rope_workload, BenchOutputFormat,
    DenseBenchResultRecord, DenseMetalOperator, DenseOperatorBenchOptions, METAL_BACKEND_ID,
    QWEN35_ATTENTION_HEADS, QWEN35_HEAD_DIM, QWEN35_HIDDEN_SIZE, QWEN35_INTERMEDIATE_SIZE,
    QWEN35_KV_HEADS, QWEN35_ROPE_THETA, QWEN35_ROTARY_DIM,
};
use ironspark_runtime::backend::metal::{
    CausalAttentionF32Dispatch, DecodeAttentionF32Dispatch, MetalRuntime, RopeF32Dispatch,
};
use ironspark_runtime::bench::{run_benchmark, BenchCase};
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", dense_operator_bench_usage());
        return Ok(());
    }
    let options = DenseOperatorBenchOptions::parse(args)?;
    let runtime = MetalRuntime::new()?;
    for op in options.op().selected_ops() {
        let record = run_dense_operator_bench(&runtime, &options, op)?;
        match options.output_format() {
            BenchOutputFormat::Line => println!("{}", record.to_line()),
            BenchOutputFormat::Json => println!("{}", record.to_json_line()?),
        }
    }
    Ok(())
}

fn run_dense_operator_bench(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
    op: DenseMetalOperator,
) -> Result<DenseBenchResultRecord> {
    match op {
        DenseMetalOperator::All => unreachable!("all must be expanded before running"),
        DenseMetalOperator::RmsNorm => bench_rms_norm(runtime, options),
        DenseMetalOperator::Rope => bench_rope(runtime, options),
        DenseMetalOperator::CausalAttention => bench_causal_attention(runtime, options),
        DenseMetalOperator::CausalAttentionF16 => bench_causal_attention_f16(runtime, options),
        DenseMetalOperator::CausalAttentionF16FromF32 => {
            bench_causal_attention_f16_from_f32(runtime, options)
        }
        DenseMetalOperator::CausalAttentionF16Native => {
            bench_causal_attention_f16_native(runtime, options)
        }
        DenseMetalOperator::CausalAttentionF16Flash => {
            bench_causal_attention_f16_flash(runtime, options)
        }
        DenseMetalOperator::DecodeAttention => bench_decode_attention(runtime, options),
        DenseMetalOperator::DecodeAttentionCached => {
            bench_decode_attention_cached(runtime, options)
        }
        DenseMetalOperator::SiluMul => bench_silu_mul(runtime, options),
        DenseMetalOperator::Add => bench_add(runtime, options),
    }
}

fn bench_rms_norm(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let rows = options.seq_len();
    let element_count = rows * QWEN35_HIDDEN_SIZE;
    let input_values = patterned_values(element_count, 0.03125);
    let weight_values = patterned_values(QWEN35_HIDDEN_SIZE, 0.01);
    let input = runtime.buffer_from_f32_slice(&input_values)?;
    let weight = runtime.buffer_from_f32_slice(&weight_values)?;
    let output = runtime.alloc_buffer(element_count * std::mem::size_of::<f32>())?;
    let result = run_benchmark(
        BenchCase::new(
            "rms_norm_f32",
            "qwen35_micro",
            format!("[{rows},{QWEN35_HIDDEN_SIZE}]"),
        ),
        options.bench_config(),
        rms_norm_workload(rows, QWEN35_HIDDEN_SIZE),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_rms_norm_f32(
                &input,
                &weight,
                &output,
                rows,
                QWEN35_HIDDEN_SIZE,
                1.0e-6,
            )?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}

fn bench_rope(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let seq_len = options.seq_len();
    let rows = seq_len * QWEN35_ATTENTION_HEADS;
    let element_count = rows * QWEN35_HEAD_DIM;
    let input_values = patterned_values(element_count, 0.00390625);
    let input = runtime.buffer_from_f32_slice(&input_values)?;
    let output = runtime.alloc_buffer(element_count * std::mem::size_of::<f32>())?;
    let dispatch = RopeF32Dispatch {
        seq_len,
        num_heads: QWEN35_ATTENTION_HEADS,
        head_dim: QWEN35_HEAD_DIM,
        rotary_dim: QWEN35_ROTARY_DIM,
        theta: QWEN35_ROPE_THETA,
    };
    let result = run_benchmark(
        BenchCase::new(
            "rope_f32",
            "qwen35_micro",
            format!("[{rows},{QWEN35_HEAD_DIM}],rotary={QWEN35_ROTARY_DIM}"),
        ),
        options.bench_config(),
        rope_workload(
            seq_len,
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
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}

fn bench_causal_attention(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let seq_len = options.seq_len();
    let q_count = seq_len * QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let kv_count = seq_len * QWEN35_KV_HEADS * QWEN35_HEAD_DIM;
    let q_values = patterned_values(q_count, 0.00390625);
    let k_values = patterned_values(kv_count, 0.004);
    let v_values = patterned_values(kv_count, 0.0045);
    let q = runtime.buffer_from_f32_slice(&q_values)?;
    let k = runtime.buffer_from_f32_slice(&k_values)?;
    let v = runtime.buffer_from_f32_slice(&v_values)?;
    let output = runtime.alloc_buffer(q_count * std::mem::size_of::<f32>())?;
    let dispatch = CausalAttentionF32Dispatch {
        seq_len,
        num_heads: QWEN35_ATTENTION_HEADS,
        num_kv_heads: QWEN35_KV_HEADS,
        head_dim: QWEN35_HEAD_DIM,
    };
    let result = run_benchmark(
        BenchCase::new(
            "causal_attention_f32",
            "qwen35_micro",
            format!(
                "seq={seq_len} heads={QWEN35_ATTENTION_HEADS} kv_heads={QWEN35_KV_HEADS} head_dim={QWEN35_HEAD_DIM}"
            ),
        ),
        options.bench_config(),
        causal_attention_workload(
            seq_len,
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
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}

fn bench_causal_attention_f16(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let seq_len = options.seq_len();
    let q_count = seq_len * QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let kv_count = seq_len * QWEN35_KV_HEADS * QWEN35_HEAD_DIM;
    let q_values = patterned_values(q_count, 0.00390625);
    let k_values = patterned_values(kv_count, 0.004);
    let v_values = patterned_values(kv_count, 0.0045);
    let q_f32 = runtime.buffer_from_f32_slice(&q_values)?;
    let k_f32 = runtime.buffer_from_f32_slice(&k_values)?;
    let v_f32 = runtime.buffer_from_f32_slice(&v_values)?;
    let q = runtime.alloc_buffer(q_count * std::mem::size_of::<u16>())?;
    let k = runtime.alloc_buffer(kv_count * std::mem::size_of::<u16>())?;
    let v = runtime.alloc_buffer(kv_count * std::mem::size_of::<u16>())?;
    let output = runtime.alloc_buffer(q_count * std::mem::size_of::<f32>())?;
    let dispatch = CausalAttentionF32Dispatch {
        seq_len,
        num_heads: QWEN35_ATTENTION_HEADS,
        num_kv_heads: QWEN35_KV_HEADS,
        head_dim: QWEN35_HEAD_DIM,
    };
    {
        let mut commands = runtime.begin_commands()?;
        commands.encode_f32_to_f16(&q_f32, &q, q_count)?;
        commands.encode_f32_to_f16(&k_f32, &k, kv_count)?;
        commands.encode_f32_to_f16(&v_f32, &v, kv_count)?;
        commands.commit_and_wait()?;
    }
    let result = run_benchmark(
        BenchCase::new(
            "causal_attention_f16",
            "qwen35_micro",
            format!(
                "seq={seq_len} heads={QWEN35_ATTENTION_HEADS} kv_heads={QWEN35_KV_HEADS} head_dim={QWEN35_HEAD_DIM}"
            ),
        ),
        options.bench_config(),
        causal_attention_workload(
            seq_len,
            QWEN35_ATTENTION_HEADS,
            QWEN35_KV_HEADS,
            QWEN35_HEAD_DIM,
        ),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_causal_attention_f16_f32(&q, &k, &v, &output, dispatch)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}

fn bench_causal_attention_f16_from_f32(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let seq_len = options.seq_len();
    let q_count = seq_len * QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let kv_count = seq_len * QWEN35_KV_HEADS * QWEN35_HEAD_DIM;
    let q_values = patterned_values(q_count, 0.00390625);
    let k_values = patterned_values(kv_count, 0.004);
    let v_values = patterned_values(kv_count, 0.0045);
    let q_f32 = runtime.buffer_from_f32_slice(&q_values)?;
    let k_f32 = runtime.buffer_from_f32_slice(&k_values)?;
    let v_f32 = runtime.buffer_from_f32_slice(&v_values)?;
    let q = runtime.alloc_buffer(q_count * std::mem::size_of::<u16>())?;
    let k = runtime.alloc_buffer(kv_count * std::mem::size_of::<u16>())?;
    let v = runtime.alloc_buffer(kv_count * std::mem::size_of::<u16>())?;
    let output = runtime.alloc_buffer(q_count * std::mem::size_of::<f32>())?;
    let dispatch = CausalAttentionF32Dispatch {
        seq_len,
        num_heads: QWEN35_ATTENTION_HEADS,
        num_kv_heads: QWEN35_KV_HEADS,
        head_dim: QWEN35_HEAD_DIM,
    };
    let result = run_benchmark(
        BenchCase::new(
            "causal_attention_f16_from_f32",
            "qwen35_micro",
            format!(
                "seq={seq_len} heads={QWEN35_ATTENTION_HEADS} kv_heads={QWEN35_KV_HEADS} head_dim={QWEN35_HEAD_DIM}"
            ),
        ),
        options.bench_config(),
        causal_attention_workload(
            seq_len,
            QWEN35_ATTENTION_HEADS,
            QWEN35_KV_HEADS,
            QWEN35_HEAD_DIM,
        ),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_f32_to_f16(&q_f32, &q, q_count)?;
            commands.encode_f32_to_f16(&k_f32, &k, kv_count)?;
            commands.encode_f32_to_f16(&v_f32, &v, kv_count)?;
            commands.encode_causal_attention_f16_f32(&q, &k, &v, &output, dispatch)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}

fn bench_causal_attention_f16_native(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let seq_len = options.seq_len();
    let q_count = seq_len * QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let kv_count = seq_len * QWEN35_KV_HEADS * QWEN35_HEAD_DIM;
    let q_values = patterned_values(q_count, 0.00390625);
    let k_values = patterned_values(kv_count, 0.004);
    let v_values = patterned_values(kv_count, 0.0045);
    let q_f32 = runtime.buffer_from_f32_slice(&q_values)?;
    let k_f32 = runtime.buffer_from_f32_slice(&k_values)?;
    let v_f32 = runtime.buffer_from_f32_slice(&v_values)?;
    let q = runtime.alloc_buffer(q_count * std::mem::size_of::<u16>())?;
    let k = runtime.alloc_buffer(kv_count * std::mem::size_of::<u16>())?;
    let v = runtime.alloc_buffer(kv_count * std::mem::size_of::<u16>())?;
    let output = runtime.alloc_buffer(q_count * std::mem::size_of::<f32>())?;
    let dispatch = CausalAttentionF32Dispatch {
        seq_len,
        num_heads: QWEN35_ATTENTION_HEADS,
        num_kv_heads: QWEN35_KV_HEADS,
        head_dim: QWEN35_HEAD_DIM,
    };
    {
        let mut commands = runtime.begin_commands()?;
        commands.encode_f32_to_f16(&q_f32, &q, q_count)?;
        commands.encode_f32_to_f16(&k_f32, &k, kv_count)?;
        commands.encode_f32_to_f16(&v_f32, &v, kv_count)?;
        commands.commit_and_wait()?;
    }
    let result = run_benchmark(
        BenchCase::new(
            "causal_attention_f16_native",
            "qwen35_micro",
            format!(
                "seq={seq_len} heads={QWEN35_ATTENTION_HEADS} kv_heads={QWEN35_KV_HEADS} head_dim={QWEN35_HEAD_DIM}"
            ),
        ),
        options.bench_config(),
        causal_attention_workload(
            seq_len,
            QWEN35_ATTENTION_HEADS,
            QWEN35_KV_HEADS,
            QWEN35_HEAD_DIM,
        ),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_causal_attention_f16_native_f32(&q, &k, &v, &output, dispatch)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}

fn bench_causal_attention_f16_flash(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let seq_len = options.seq_len();
    let q_count = seq_len * QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let kv_count = seq_len * QWEN35_KV_HEADS * QWEN35_HEAD_DIM;
    let q_values = patterned_values(q_count, 0.00390625);
    let k_values = patterned_values(kv_count, 0.004);
    let v_values = patterned_values(kv_count, 0.0045);
    let q_f32 = runtime.buffer_from_f32_slice(&q_values)?;
    let k_f32 = runtime.buffer_from_f32_slice(&k_values)?;
    let v_f32 = runtime.buffer_from_f32_slice(&v_values)?;
    let q = runtime.alloc_buffer(q_count * std::mem::size_of::<u16>())?;
    let k = runtime.alloc_buffer(kv_count * std::mem::size_of::<u16>())?;
    let v = runtime.alloc_buffer(kv_count * std::mem::size_of::<u16>())?;
    let output = runtime.alloc_buffer(q_count * std::mem::size_of::<f32>())?;
    let dispatch = CausalAttentionF32Dispatch {
        seq_len,
        num_heads: QWEN35_ATTENTION_HEADS,
        num_kv_heads: QWEN35_KV_HEADS,
        head_dim: QWEN35_HEAD_DIM,
    };
    {
        let mut commands = runtime.begin_commands()?;
        commands.encode_f32_to_f16_head_major(
            &q_f32,
            &q,
            seq_len,
            QWEN35_ATTENTION_HEADS,
            QWEN35_HEAD_DIM,
        )?;
        commands.encode_f32_to_f16_head_major(
            &k_f32,
            &k,
            seq_len,
            QWEN35_KV_HEADS,
            QWEN35_HEAD_DIM,
        )?;
        commands.encode_f32_to_f16_head_major(
            &v_f32,
            &v,
            seq_len,
            QWEN35_KV_HEADS,
            QWEN35_HEAD_DIM,
        )?;
        commands.commit_and_wait()?;
    }
    let result = run_benchmark(
        BenchCase::new(
            "causal_attention_f16_flash",
            "qwen35_micro",
            format!(
                "seq={seq_len} heads={QWEN35_ATTENTION_HEADS} kv_heads={QWEN35_KV_HEADS} head_dim={QWEN35_HEAD_DIM}"
            ),
        ),
        options.bench_config(),
        causal_attention_workload(
            seq_len,
            QWEN35_ATTENTION_HEADS,
            QWEN35_KV_HEADS,
            QWEN35_HEAD_DIM,
        ),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_causal_attention_f16_flash_f32(&q, &k, &v, &output, dispatch)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}

fn bench_decode_attention(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let kv_len = options.kv_len();
    let q_count = QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let kv_count = kv_len * QWEN35_KV_HEADS * QWEN35_HEAD_DIM;
    let q_values = patterned_values(q_count, 0.00390625);
    let k_values = patterned_values(kv_count, 0.004);
    let v_values = patterned_values(kv_count, 0.0045);
    let q = runtime.buffer_from_f32_slice(&q_values)?;
    let k = runtime.buffer_from_f32_slice(&k_values)?;
    let v = runtime.buffer_from_f32_slice(&v_values)?;
    let output = runtime.alloc_buffer(q_count * std::mem::size_of::<f32>())?;
    let dispatch = DecodeAttentionF32Dispatch {
        kv_len,
        num_heads: QWEN35_ATTENTION_HEADS,
        num_kv_heads: QWEN35_KV_HEADS,
        head_dim: QWEN35_HEAD_DIM,
    };
    let result = run_benchmark(
        BenchCase::new(
            "decode_attention_f32",
            "qwen35_micro",
            format!(
                "kv={kv_len} heads={QWEN35_ATTENTION_HEADS} kv_heads={QWEN35_KV_HEADS} head_dim={QWEN35_HEAD_DIM}"
            ),
        ),
        options.bench_config(),
        decode_attention_workload(
            kv_len,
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
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}

fn bench_decode_attention_cached(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let kv_len = options.kv_len();
    let q_count = QWEN35_ATTENTION_HEADS * QWEN35_HEAD_DIM;
    let kv_rows = kv_len * QWEN35_KV_HEADS;
    let kv_count = kv_rows * QWEN35_HEAD_DIM;
    let q_values = patterned_values(q_count, 0.00390625);
    let k_values = patterned_values(kv_count, 0.004);
    let v_values = patterned_values(kv_count, 0.0045);
    let q = runtime.tensor_from_f32_slice([QWEN35_ATTENTION_HEADS, QWEN35_HEAD_DIM], &q_values)?;
    let k = runtime.tensor_from_f32_slice([kv_rows, QWEN35_HEAD_DIM], &k_values)?;
    let v = runtime.tensor_from_f32_slice([kv_rows, QWEN35_HEAD_DIM], &v_values)?;
    let mut cache = runtime.alloc_f32_kv_cache(kv_len, QWEN35_KV_HEADS, QWEN35_HEAD_DIM)?;
    runtime.append_f32_kv_cache(&mut cache, &k, &v)?;
    let result = run_benchmark(
        BenchCase::new(
            "decode_attention_f32",
            "qwen35_cached",
            format!(
                "kv={kv_len} heads={QWEN35_ATTENTION_HEADS} kv_heads={QWEN35_KV_HEADS} head_dim={QWEN35_HEAD_DIM}"
            ),
        ),
        options.bench_config(),
        decode_attention_workload(
            kv_len,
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
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}

fn bench_silu_mul(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let rows = options.seq_len();
    let element_count = rows * QWEN35_INTERMEDIATE_SIZE;
    let gate_values = patterned_values(element_count, 0.0125);
    let up_values = patterned_values(element_count, 0.011);
    let gate = runtime.buffer_from_f32_slice(&gate_values)?;
    let up = runtime.buffer_from_f32_slice(&up_values)?;
    let output = runtime.alloc_buffer(element_count * std::mem::size_of::<f32>())?;
    let result = run_benchmark(
        BenchCase::new(
            "silu_mul_f32",
            "qwen35_micro",
            format!("[{rows},{QWEN35_INTERMEDIATE_SIZE}]"),
        ),
        options.bench_config(),
        elementwise_workload(element_count, 8),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_silu_mul_f32(&gate, &up, &output, element_count)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}

fn bench_add(
    runtime: &MetalRuntime,
    options: &DenseOperatorBenchOptions,
) -> Result<DenseBenchResultRecord> {
    let rows = options.seq_len();
    let element_count = rows * QWEN35_HIDDEN_SIZE;
    let left_values = patterned_values(element_count, 0.02);
    let right_values = patterned_values(element_count, 0.015);
    let left = runtime.buffer_from_f32_slice(&left_values)?;
    let right = runtime.buffer_from_f32_slice(&right_values)?;
    let output = runtime.alloc_buffer(element_count * std::mem::size_of::<f32>())?;
    let result = run_benchmark(
        BenchCase::new(
            "add_f32",
            "qwen35_micro",
            format!("[{rows},{QWEN35_HIDDEN_SIZE}]"),
        ),
        options.bench_config(),
        elementwise_workload(element_count, 1),
        || {
            let mut commands = runtime.begin_commands()?;
            commands.encode_add_f32(&left, &right, &output, element_count)?;
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;
    Ok(DenseBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        &result,
    ))
}
