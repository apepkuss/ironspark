use std::env;

use ironspark_bench::{
    metal_operator_bench_usage, patterned_q4_values, patterned_values, q4_linear_workload,
    BenchOutputFormat, BenchResultRecord, MetalOperatorBenchOptions, METAL_BACKEND_ID,
};
use ironspark_runtime::backend::metal::{LinearQ4F32Dispatch, MetalRuntime};
use ironspark_runtime::bench::{run_benchmark, BenchCase};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::quant::Q4AffineMatrix;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", metal_operator_bench_usage());
        return Ok(());
    }
    let options = MetalOperatorBenchOptions::parse(args)?;
    let record = run_q4_linear_bench(&options)?;
    match options.output_format() {
        BenchOutputFormat::Line => {
            println!(
                "backend={} shape_name={} batch={} in_features={} out_features={} group_size={} mean_us={:.3} min_us={:.3} p50_us={:.3} p95_us={:.3} max_us={:.3}",
                METAL_BACKEND_ID,
                options.shape().name(),
                options.batch_size(),
                options.shape().in_features(),
                options.shape().out_features(),
                options.shape().group_size(),
                record.latency_us().mean,
                record.latency_us().min,
                record.latency_us().p50,
                record.latency_us().p95,
                record.latency_us().max,
            );
        }
        BenchOutputFormat::Json => println!("{}", record.to_json_line()?),
    }
    Ok(())
}

fn run_q4_linear_bench(options: &MetalOperatorBenchOptions) -> Result<BenchResultRecord> {
    let runtime = MetalRuntime::new()?;
    let shape = options.shape();
    let batch_size = options.batch_size();
    let in_features = shape.in_features();
    let out_features = shape.out_features();
    let group_size = shape.group_size();
    let groups_per_row = in_features / group_size;

    let input_values = patterned_values(batch_size * in_features, 0.00390625);
    let q4_values = patterned_q4_values(out_features * in_features);
    let q4_groups = out_features * groups_per_row;
    let q4_scales = patterned_values(q4_groups, 0.0005);
    let q4_biases = patterned_values(q4_groups, 0.01);
    let q4_weight = Q4AffineMatrix::from_unpacked(
        [out_features, in_features],
        group_size,
        &q4_values,
        &q4_scales,
        &q4_biases,
    )?;
    let q4_metal_weight = runtime.upload_q4_affine(&q4_weight)?;
    let input = runtime.buffer_from_f32_slice(&input_values)?;
    let output = runtime.alloc_buffer(batch_size * out_features * std::mem::size_of::<f32>())?;
    let explicit_split_count = match options.kernel() {
        ironspark_bench::MetalQ4Kernel::QmvFastSplitK3 => Some(3_usize),
        ironspark_bench::MetalQ4Kernel::QmvFastSplitK5 => Some(5_usize),
        ironspark_bench::MetalQ4Kernel::QmvFastSplitK6 => Some(6_usize),
        _ => None,
    };
    let split_partial_output = if let Some(split_count) = explicit_split_count {
        let partial_elements = split_count
            .checked_mul(batch_size)
            .and_then(|value| value.checked_mul(out_features))
            .ok_or_else(|| RuntimeError::new("qmv_fast split-K partial output overflow"))?;
        let partial_bytes = partial_elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                RuntimeError::new("qmv_fast split-K partial output byte size overflow")
            })?;
        Some(runtime.alloc_buffer(partial_bytes)?)
    } else {
        None
    };
    let dispatch = LinearQ4F32Dispatch {
        batch_size,
        in_features,
        out_features,
        group_size,
        groups_per_row,
    };
    let result = run_benchmark(
        BenchCase::new(
            options.op(),
            format!("metal_micro_{}", options.kernel().as_str()),
            shape.shape_string(options.batch_size()),
        ),
        options.bench_config(),
        q4_linear_workload(batch_size, in_features, out_features, group_size),
        || {
            let mut commands = runtime.begin_commands()?;
            match options.kernel() {
                ironspark_bench::MetalQ4Kernel::Optimized => {
                    commands.encode_linear_q4_f32_qmv_fast(
                        &input,
                        &q4_metal_weight,
                        None,
                        &output,
                        dispatch,
                    )?;
                }
                ironspark_bench::MetalQ4Kernel::QmvFast => {
                    commands.encode_linear_q4_f32_qmv_fast(
                        &input,
                        &q4_metal_weight,
                        None,
                        &output,
                        dispatch,
                    )?;
                }
                ironspark_bench::MetalQ4Kernel::QmvFastB2 => {
                    commands.encode_linear_q4_f32_qmv_fast_b2(
                        &input,
                        &q4_metal_weight,
                        None,
                        &output,
                        dispatch,
                    )?;
                }
                ironspark_bench::MetalQ4Kernel::QmvFastB4 => {
                    commands.encode_linear_q4_f32_qmv_fast_b4(
                        &input,
                        &q4_metal_weight,
                        None,
                        &output,
                        dispatch,
                    )?;
                }
                ironspark_bench::MetalQ4Kernel::QmvFastSplitK3
                | ironspark_bench::MetalQ4Kernel::QmvFastSplitK5
                | ironspark_bench::MetalQ4Kernel::QmvFastSplitK6 => {
                    let split_count = explicit_split_count.expect("explicit split-K count");
                    let partial_output = split_partial_output
                        .as_ref()
                        .expect("split-K partial output buffer");
                    commands.encode_linear_q4_f32_qmv_fast_splitk(
                        &input,
                        &q4_metal_weight,
                        partial_output,
                        dispatch,
                        split_count,
                    )?;
                    commands.encode_linear_q4_f32_qmv_fast_splitk_reduce(
                        partial_output,
                        None,
                        &output,
                        batch_size,
                        out_features,
                        split_count,
                    )?;
                }
                ironspark_bench::MetalQ4Kernel::Baseline => {
                    commands.encode_linear_q4_f32(
                        &input,
                        &q4_metal_weight,
                        None,
                        &output,
                        dispatch,
                    )?;
                }
            }
            commands.commit_and_wait()?;
            std::hint::black_box(&output);
            Ok(())
        },
    )?;

    Ok(BenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        shape.name(),
        batch_size,
        in_features,
        out_features,
        group_size,
        &result,
    ))
}
