//! Lightweight benchmark helpers for runtime operator prototyping.

use std::time::{Duration, Instant};

use crate::error::RuntimeError;
use crate::Result;

/// Warmup and measured iteration counts for a benchmark case.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BenchConfig {
    warmup_iters: usize,
    measure_iters: usize,
}

impl BenchConfig {
    pub const fn new(warmup_iters: usize, measure_iters: usize) -> Self {
        Self {
            warmup_iters,
            measure_iters,
        }
    }

    pub fn warmup_iters(self) -> usize {
        self.warmup_iters
    }

    pub fn measure_iters(self) -> usize {
        self.measure_iters
    }
}

/// Identifies one benchmark case in printed output.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BenchCase {
    op: String,
    mode: String,
    shape: String,
}

impl BenchCase {
    pub fn new(op: impl Into<String>, mode: impl Into<String>, shape: impl Into<String>) -> Self {
        Self {
            op: op.into(),
            mode: mode.into(),
            shape: shape.into(),
        }
    }
}

/// Rough per-iteration work estimate used for throughput reporting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorkloadEstimate {
    bytes_per_iter: Option<u64>,
    flops_per_iter: Option<u64>,
}

impl WorkloadEstimate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_bytes_per_iter(mut self, bytes_per_iter: u64) -> Self {
        self.bytes_per_iter = Some(bytes_per_iter);
        self
    }

    pub fn with_flops_per_iter(mut self, flops_per_iter: u64) -> Self {
        self.flops_per_iter = Some(flops_per_iter);
        self
    }

    pub fn bytes_per_iter(self) -> Option<u64> {
        self.bytes_per_iter
    }

    pub fn flops_per_iter(self) -> Option<u64> {
        self.flops_per_iter
    }
}

/// Latency statistics calculated from measured benchmark samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchStats {
    iterations: usize,
    mean_us: f64,
    min_us: f64,
    p50_us: f64,
    p95_us: f64,
    max_us: f64,
}

impl BenchStats {
    pub fn iterations(self) -> usize {
        self.iterations
    }

    pub fn mean_us(self) -> f64 {
        self.mean_us
    }

    pub fn min_us(self) -> f64 {
        self.min_us
    }

    pub fn p50_us(self) -> f64 {
        self.p50_us
    }

    pub fn p95_us(self) -> f64 {
        self.p95_us
    }

    pub fn max_us(self) -> f64 {
        self.max_us
    }
}

/// Structured benchmark result for one operator case.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchResult {
    case: BenchCase,
    config: BenchConfig,
    workload: WorkloadEstimate,
    stats: BenchStats,
}

impl BenchResult {
    pub fn from_samples(
        case: BenchCase,
        config: BenchConfig,
        workload: WorkloadEstimate,
        samples: &[Duration],
    ) -> Result<Self> {
        let stats = calculate_stats(samples)?;
        Ok(Self {
            case,
            config,
            workload,
            stats,
        })
    }

    pub fn op(&self) -> &str {
        &self.case.op
    }

    pub fn mode(&self) -> &str {
        &self.case.mode
    }

    pub fn shape(&self) -> &str {
        &self.case.shape
    }

    pub fn warmup_iters(&self) -> usize {
        self.config.warmup_iters
    }

    pub fn stats(&self) -> BenchStats {
        self.stats
    }

    pub fn gb_per_s(&self) -> Option<f64> {
        self.workload
            .bytes_per_iter
            .map(|bytes| bytes as f64 / self.mean_seconds() / 1.0e9)
    }

    pub fn gflops(&self) -> Option<f64> {
        self.workload
            .flops_per_iter
            .map(|flops| flops as f64 / self.mean_seconds() / 1.0e9)
    }

    pub fn to_line(&self) -> String {
        let mut line = format!(
            "op={} mode={} shape={} warmup={} iters={} mean_us={:.3} min_us={:.3} p50_us={:.3} p95_us={:.3} max_us={:.3}",
            self.op(),
            self.mode(),
            self.shape(),
            self.config.warmup_iters,
            self.stats.iterations,
            self.stats.mean_us,
            self.stats.min_us,
            self.stats.p50_us,
            self.stats.p95_us,
            self.stats.max_us
        );
        if let Some(gbps) = self.gb_per_s() {
            line.push_str(&format!(" gbps={gbps:.3}"));
        }
        if let Some(gflops) = self.gflops() {
            line.push_str(&format!(" gflops={gflops:.3}"));
        }
        line
    }

    fn mean_seconds(&self) -> f64 {
        self.stats.mean_us / 1_000_000.0
    }
}

/// Run a benchmark closure with warmup iterations and per-iteration timing.
pub fn run_benchmark(
    case: BenchCase,
    config: BenchConfig,
    workload: WorkloadEstimate,
    mut op: impl FnMut() -> Result<()>,
) -> Result<BenchResult> {
    if config.measure_iters == 0 {
        return Err(RuntimeError::new("benchmark measure_iters must be > 0").into());
    }

    for _ in 0..config.warmup_iters {
        op()?;
    }

    let mut samples = Vec::with_capacity(config.measure_iters);
    for _ in 0..config.measure_iters {
        let started = Instant::now();
        op()?;
        samples.push(started.elapsed());
    }

    BenchResult::from_samples(case, config, workload, &samples)
}

fn calculate_stats(samples: &[Duration]) -> Result<BenchStats> {
    if samples.is_empty() {
        return Err(RuntimeError::new("benchmark needs at least one sample").into());
    }

    let mut samples_us: Vec<f64> = samples.iter().map(duration_to_us).collect();
    samples_us.sort_by(f64::total_cmp);
    let iterations = samples_us.len();
    let sum_us = samples_us.iter().sum::<f64>();

    Ok(BenchStats {
        iterations,
        mean_us: sum_us / iterations as f64,
        min_us: samples_us[0],
        p50_us: percentile_nearest_rank(&samples_us, 0.50),
        p95_us: percentile_nearest_rank(&samples_us, 0.95),
        max_us: samples_us[iterations - 1],
    })
}

fn percentile_nearest_rank(sorted: &[f64], percentile: f64) -> f64 {
    let rank = (percentile * sorted.len() as f64).ceil() as usize;
    let index = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[index]
}

fn duration_to_us(duration: &Duration) -> f64 {
    duration.as_secs_f64() * 1_000_000.0
}
