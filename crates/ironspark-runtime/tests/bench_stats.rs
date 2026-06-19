use std::time::Duration;

use ironspark_runtime::bench::{BenchCase, BenchConfig, BenchResult, WorkloadEstimate};

#[test]
fn bench_result_calculates_latency_percentiles_and_throughput() {
    let case = BenchCase::new("linear_f32", "micro", "[2,3]x[4,3]");
    let workload = WorkloadEstimate::new()
        .with_bytes_per_iter(4_000)
        .with_flops_per_iter(8_000);
    let samples = [
        Duration::from_micros(10),
        Duration::from_micros(20),
        Duration::from_micros(30),
        Duration::from_micros(40),
        Duration::from_micros(100),
    ];

    let result =
        BenchResult::from_samples(case, BenchConfig::new(3, samples.len()), workload, &samples)
            .expect("calculate benchmark stats");

    assert_eq!(result.op(), "linear_f32");
    assert_eq!(result.mode(), "micro");
    assert_eq!(result.shape(), "[2,3]x[4,3]");
    assert_eq!(result.warmup_iters(), 3);
    assert_eq!(result.stats().iterations(), 5);
    assert_eq!(result.stats().mean_us(), 40.0);
    assert_eq!(result.stats().min_us(), 10.0);
    assert_eq!(result.stats().p50_us(), 30.0);
    assert_eq!(result.stats().p95_us(), 100.0);
    assert_eq!(result.stats().max_us(), 100.0);
    assert_close(result.gb_per_s().expect("gb/s"), 0.1, 1.0e-9);
    assert_close(result.gflops().expect("gflops"), 0.2, 1.0e-9);
}

#[test]
fn bench_result_rejects_empty_samples() {
    let error = BenchResult::from_samples(
        BenchCase::new("rms_norm_f32", "micro", "[1,4]"),
        BenchConfig::new(1, 0),
        WorkloadEstimate::new(),
        &[],
    )
    .expect_err("empty samples should fail");

    assert!(
        error.to_string().contains("at least one sample"),
        "unexpected error: {error}"
    );
}

#[test]
fn bench_result_line_contains_required_fields() {
    let result = BenchResult::from_samples(
        BenchCase::new("rms_norm_f32", "high_level", "[64,1024]"),
        BenchConfig::new(3, 2),
        WorkloadEstimate::new().with_bytes_per_iter(1_024),
        &[Duration::from_micros(5), Duration::from_micros(15)],
    )
    .expect("calculate benchmark stats");

    let line = result.to_line();

    for field in [
        "op=rms_norm_f32",
        "mode=high_level",
        "shape=[64,1024]",
        "warmup=3",
        "iters=2",
        "mean_us=10.000",
        "min_us=5.000",
        "p50_us=5.000",
        "p95_us=15.000",
        "max_us=15.000",
        "gbps=0.102",
    ] {
        assert!(line.contains(field), "missing {field} in {line}");
    }
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}
