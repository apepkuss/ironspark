//! Cross-backend benchmark tooling for ironspark.

use std::ffi::OsStr;

use ironspark_runtime::bench::{BenchConfig, BenchResult, WorkloadEstimate};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;
use serde::Serialize;

pub const METAL_BACKEND_ID: &str = "metal-ironspark";
pub const Q4_LINEAR_OP: &str = "q4_linear";
pub const QWEN35_Q4_GROUP_SIZE: usize = 64;
pub const QWEN35_HIDDEN_SIZE: usize = 2560;
pub const QWEN35_INTERMEDIATE_SIZE: usize = 9216;

const DEFAULT_WARMUP_ITERS: usize = 10;
const DEFAULT_MEASURE_ITERS: usize = 100;

const Q4_LINEAR_SHAPES: &[Q4LinearShape] = &[
    Q4LinearShape::new(
        "qwen35_hidden",
        QWEN35_HIDDEN_SIZE,
        QWEN35_HIDDEN_SIZE,
        QWEN35_Q4_GROUP_SIZE,
    ),
    Q4LinearShape::new(
        "qwen35_mlp_up",
        QWEN35_HIDDEN_SIZE,
        QWEN35_INTERMEDIATE_SIZE,
        QWEN35_Q4_GROUP_SIZE,
    ),
    Q4LinearShape::new(
        "qwen35_mlp_down",
        QWEN35_INTERMEDIATE_SIZE,
        QWEN35_HIDDEN_SIZE,
        QWEN35_Q4_GROUP_SIZE,
    ),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BenchOutputFormat {
    Line,
    Json,
}

impl BenchOutputFormat {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "line" => Ok(Self::Line),
            "json" => Ok(Self::Json),
            _ => Err(RuntimeError::new(format!(
                "unknown bench output format {value}; expected line or json"
            ))
            .into()),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Q4LinearShape {
    name: &'static str,
    in_features: usize,
    out_features: usize,
    group_size: usize,
}

impl Q4LinearShape {
    pub const fn new(
        name: &'static str,
        in_features: usize,
        out_features: usize,
        group_size: usize,
    ) -> Self {
        Self {
            name,
            in_features,
            out_features,
            group_size,
        }
    }

    pub fn named(name: &str) -> Result<Self> {
        Q4_LINEAR_SHAPES
            .iter()
            .copied()
            .find(|shape| shape.name == name)
            .ok_or_else(|| RuntimeError::new(format!("unknown q4_linear shape {name}")).into())
    }

    pub fn all() -> &'static [Self] {
        Q4_LINEAR_SHAPES
    }

    pub fn name(self) -> &'static str {
        self.name
    }

    pub fn in_features(self) -> usize {
        self.in_features
    }

    pub fn out_features(self) -> usize {
        self.out_features
    }

    pub fn group_size(self) -> usize {
        self.group_size
    }

    pub fn shape_string(self, batch_size: usize) -> String {
        format!(
            "[{},{}]xq4[{},{}],g={}",
            batch_size, self.in_features, self.out_features, self.in_features, self.group_size
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MetalOperatorBenchOptions {
    op: String,
    shape: Q4LinearShape,
    batch_size: usize,
    bench_config: BenchConfig,
    output_format: BenchOutputFormat,
}

impl MetalOperatorBenchOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut op = None;
        let mut shape = None;
        let mut batch_size = 1_usize;
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;

        let mut args = args.into_iter();
        let _program = args.next();
        while let Some(arg) = args.next() {
            let arg = arg.as_ref().to_string_lossy();
            match arg.as_ref() {
                "--op" => {
                    op = Some(next_value(&mut args, "--op")?);
                }
                "--shape" => {
                    shape = Some(Q4LinearShape::named(&next_value(&mut args, "--shape")?)?);
                }
                "--batch" => {
                    batch_size = parse_usize(next_value(&mut args, "--batch")?, "batch")?;
                }
                "--warmup" => {
                    warmup_iters = parse_usize(next_value(&mut args, "--warmup")?, "warmup")?;
                }
                "--iters" => {
                    measure_iters = parse_usize(next_value(&mut args, "--iters")?, "iters")?;
                }
                "--format" => {
                    output_format = BenchOutputFormat::parse(&next_value(&mut args, "--format")?)?;
                }
                "--help" | "-h" => {
                    return Err(RuntimeError::new(metal_operator_bench_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown metal_operator_bench argument {arg}"
                    ))
                    .into());
                }
            }
        }

        let op = op.unwrap_or_else(|| Q4_LINEAR_OP.to_string());
        if op != Q4_LINEAR_OP {
            return Err(RuntimeError::new(format!(
                "unsupported metal_operator_bench op {op}; only q4_linear is supported"
            ))
            .into());
        }
        if batch_size == 0 {
            return Err(RuntimeError::new("metal_operator_bench batch must be > 0").into());
        }
        if measure_iters == 0 {
            return Err(RuntimeError::new("metal_operator_bench iters must be > 0").into());
        }

        Ok(Self {
            op,
            shape: shape.unwrap_or(Q4_LINEAR_SHAPES[0]),
            batch_size,
            bench_config: BenchConfig::new(warmup_iters, measure_iters),
            output_format,
        })
    }

    pub fn op(&self) -> &str {
        &self.op
    }

    pub fn shape(&self) -> Q4LinearShape {
        self.shape
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn bench_config(&self) -> BenchConfig {
        self.bench_config
    }

    pub fn output_format(&self) -> BenchOutputFormat {
        self.output_format
    }
}

pub fn metal_operator_bench_usage() -> &'static str {
    "usage: metal_operator_bench [--op q4_linear] [--shape qwen35_hidden|qwen35_mlp_up|qwen35_mlp_down] [--batch N] [--warmup N] [--iters N] [--format line|json]"
}

pub fn q4_linear_workload(
    batch_size: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
) -> WorkloadEstimate {
    let groups_per_row = in_features / group_size;
    let input_bytes = batch_size * in_features * std::mem::size_of::<f32>();
    let q4_weight_bytes = out_features * in_features / 2;
    let q4_metadata_bytes = 2 * out_features * groups_per_row * std::mem::size_of::<f32>();
    let output_bytes = batch_size * out_features * std::mem::size_of::<f32>();
    let flops = 2 * batch_size * in_features * out_features;

    WorkloadEstimate::new()
        .with_bytes_per_iter(
            (input_bytes + q4_weight_bytes + q4_metadata_bytes + output_bytes) as u64,
        )
        .with_flops_per_iter(flops as u64)
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BenchResultRecord {
    backend: String,
    op: String,
    mode: String,
    shape: String,
    shape_name: String,
    batch: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
    warmup: usize,
    iters: usize,
    latency_us: LatencyRecord,
    gbps: Option<f64>,
    gflops: Option<f64>,
}

impl BenchResultRecord {
    #[allow(clippy::too_many_arguments)]
    pub fn from_runtime_result(
        backend: impl Into<String>,
        shape_name: impl Into<String>,
        batch: usize,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        result: &BenchResult,
    ) -> Self {
        let stats = result.stats();
        Self {
            backend: backend.into(),
            op: result.op().to_string(),
            mode: result.mode().to_string(),
            shape: result.shape().to_string(),
            shape_name: shape_name.into(),
            batch,
            in_features,
            out_features,
            group_size,
            warmup: result.warmup_iters(),
            iters: stats.iterations(),
            latency_us: LatencyRecord {
                mean: stats.mean_us(),
                min: stats.min_us(),
                p50: stats.p50_us(),
                p95: stats.p95_us(),
                max: stats.max_us(),
            },
            gbps: result.gb_per_s(),
            gflops: result.gflops(),
        }
    }

    pub fn latency_us(&self) -> LatencyRecord {
        self.latency_us
    }

    pub fn to_json_line(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            RuntimeError::new(format!("failed to serialize bench record: {error}")).into()
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct LatencyRecord {
    pub mean: f64,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub max: f64,
}

pub fn patterned_values(count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|index| (((index % 23) as f32) - 11.0) * scale)
        .collect()
}

pub fn patterned_q4_values(count: usize) -> Vec<u8> {
    (0..count).map(|index| (index % 16) as u8).collect()
}

fn next_value<I, S>(args: &mut I, name: &str) -> Result<String>
where
    I: Iterator<Item = S>,
    S: AsRef<OsStr>,
{
    args.next()
        .map(|value| value.as_ref().to_string_lossy().into_owned())
        .ok_or_else(|| RuntimeError::new(format!("{name} requires a value")).into())
}

fn parse_usize(value: String, name: &str) -> Result<usize> {
    value
        .parse::<usize>()
        .map_err(|error| RuntimeError::new(format!("{name} must be a usize: {error}")).into())
}
