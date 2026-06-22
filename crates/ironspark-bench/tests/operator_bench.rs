use std::time::Duration;

use ironspark_bench::{
    q4_linear_workload, BenchOutputFormat, BenchResultRecord, LatencyRecord,
    MetalOperatorBenchOptions, Q4LinearShape,
};
use ironspark_runtime::bench::{BenchCase, BenchConfig, BenchResult, WorkloadEstimate};

#[test]
fn qwen35_q4_linear_shape_matrix_contains_core_projection_profiles() {
    let hidden = Q4LinearShape::named("qwen35_hidden").expect("hidden shape");
    assert_eq!(hidden.name(), "qwen35_hidden");
    assert_eq!(hidden.in_features(), 2560);
    assert_eq!(hidden.out_features(), 2560);
    assert_eq!(hidden.group_size(), 64);
    assert_eq!(hidden.shape_string(1), "[1,2560]xq4[2560,2560],g=64");

    let mlp_up = Q4LinearShape::named("qwen35_mlp_up").expect("mlp up shape");
    assert_eq!(mlp_up.in_features(), 2560);
    assert_eq!(mlp_up.out_features(), 9216);

    let mlp_down = Q4LinearShape::named("qwen35_mlp_down").expect("mlp down shape");
    assert_eq!(mlp_down.in_features(), 9216);
    assert_eq!(mlp_down.out_features(), 2560);
}

#[test]
fn metal_operator_bench_options_parse_q4_linear_json_run() {
    let options = MetalOperatorBenchOptions::parse([
        "metal_operator_bench",
        "--op",
        "q4_linear",
        "--shape",
        "qwen35_mlp_up",
        "--batch",
        "16",
        "--warmup",
        "3",
        "--iters",
        "11",
        "--format",
        "json",
    ])
    .expect("parse metal bench options");

    assert_eq!(options.op(), "q4_linear");
    assert_eq!(options.shape().name(), "qwen35_mlp_up");
    assert_eq!(options.batch_size(), 16);
    assert_eq!(options.bench_config(), BenchConfig::new(3, 11));
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}

#[test]
fn metal_operator_bench_options_reject_unknown_shape() {
    let error = MetalOperatorBenchOptions::parse([
        "metal_operator_bench",
        "--op",
        "q4_linear",
        "--shape",
        "made_up",
    ])
    .expect_err("unknown shape should fail");

    assert!(
        error.to_string().contains("unknown q4_linear shape"),
        "unexpected error: {error}"
    );
}

#[test]
fn q4_linear_workload_counts_q4_weight_bytes_and_dense_io() {
    let workload = q4_linear_workload(2, 2560, 9216, 64);

    assert_eq!(
        workload.bytes_per_iter(),
        Some(2 * 2560 * 4 + 9216 * 2560 / 2 + 2 * 9216 * (2560 / 64) * 4 + 2 * 9216 * 4)
    );
    assert_eq!(workload.flops_per_iter(), Some(2 * 2 * 2560 * 9216));
}

#[test]
fn bench_result_record_serializes_backend_shape_and_latency() {
    let result = BenchResult::from_samples(
        BenchCase::new("q4_linear", "metal_micro", "[1,2560]xq4[2560,2560],g=64"),
        BenchConfig::new(2, 3),
        WorkloadEstimate::new()
            .with_bytes_per_iter(1024)
            .with_flops_per_iter(2048),
        &[
            Duration::from_micros(10),
            Duration::from_micros(20),
            Duration::from_micros(40),
        ],
    )
    .expect("bench result");

    let record = BenchResultRecord::from_runtime_result(
        "metal-ironspark",
        "qwen35_hidden",
        1,
        2560,
        2560,
        64,
        &result,
    );
    let json = serde_json::to_string(&record).expect("serialize record");

    assert!(json.contains(r#""backend":"metal-ironspark""#));
    assert!(json.contains(r#""shape_name":"qwen35_hidden""#));
    assert!(json.contains(r#""batch":1"#));
    assert!(json.contains(r#""in_features":2560"#));
    assert!(json.contains(r#""out_features":2560"#));
    assert_eq!(
        record.latency_us(),
        LatencyRecord {
            mean: 70.0 / 3.0,
            min: 10.0,
            p50: 20.0,
            p95: 40.0,
            max: 40.0,
        }
    );
}
