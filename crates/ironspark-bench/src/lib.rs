//! Cross-backend benchmark tooling for ironspark.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use ironspark_runtime::bench::{BenchConfig, BenchResult, WorkloadEstimate};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;
use serde::{Deserialize, Serialize};

pub const METAL_BACKEND_ID: &str = "metal-ironspark";
pub const MLXCPP_NAX_BACKEND_ID: &str = "mlxcpp-nax";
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

    pub fn from_json_line(line: &str) -> Result<Self> {
        serde_json::from_str(line).map_err(|error| {
            RuntimeError::new(format!("failed to parse bench record JSON: {error}")).into()
        })
    }

    pub fn backend(&self) -> &str {
        &self.backend
    }

    pub fn op(&self) -> &str {
        &self.op
    }

    pub fn mode(&self) -> &str {
        &self.mode
    }

    pub fn shape(&self) -> &str {
        &self.shape
    }

    pub fn shape_name(&self) -> &str {
        &self.shape_name
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    pub fn group_size(&self) -> usize {
        self.group_size
    }

    pub fn warmup(&self) -> usize {
        self.warmup
    }

    pub fn iters(&self) -> usize {
        self.iters
    }

    pub fn gbps(&self) -> Option<f64> {
        self.gbps
    }

    pub fn gflops(&self) -> Option<f64> {
        self.gflops
    }

    pub fn to_json_line(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            RuntimeError::new(format!("failed to serialize bench record: {error}")).into()
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperatorCompareOptions {
    metal_bin: PathBuf,
    mlxcpp_bin: PathBuf,
    shapes: Vec<Q4LinearShape>,
    batches: Vec<usize>,
    warmup_iters: usize,
    measure_iters: usize,
    output_format: BenchOutputFormat,
}

impl OperatorCompareOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut metal_bin = PathBuf::from("target/release/metal_operator_bench");
        let mut mlxcpp_bin = PathBuf::from("target/mlxcpp_operator_bench/mlxcpp_operator_bench");
        let mut shapes = Vec::new();
        let mut batches = Vec::new();
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;

        let mut args = args.into_iter();
        let _program = args.next();
        while let Some(arg) = args.next() {
            let arg = arg.as_ref().to_string_lossy();
            match arg.as_ref() {
                "--metal-bin" => {
                    metal_bin = PathBuf::from(next_value(&mut args, "--metal-bin")?);
                }
                "--mlxcpp-bin" => {
                    mlxcpp_bin = PathBuf::from(next_value(&mut args, "--mlxcpp-bin")?);
                }
                "--shape" => {
                    shapes.push(Q4LinearShape::named(&next_value(&mut args, "--shape")?)?);
                }
                "--batch" => {
                    batches.extend(parse_usize_list(
                        next_value(&mut args, "--batch")?,
                        "batch",
                    )?);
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
                    return Err(RuntimeError::new(operator_compare_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown operator_compare argument {arg}"
                    ))
                    .into());
                }
            }
        }

        if shapes.is_empty() {
            shapes.extend_from_slice(Q4LinearShape::all());
        }
        if batches.is_empty() {
            batches = vec![1, 2, 4, 8, 16, 32];
        }
        if batches.contains(&0) {
            return Err(RuntimeError::new("operator_compare batch must be > 0").into());
        }
        if measure_iters == 0 {
            return Err(RuntimeError::new("operator_compare iters must be > 0").into());
        }

        Ok(Self {
            metal_bin,
            mlxcpp_bin,
            shapes,
            batches,
            warmup_iters,
            measure_iters,
            output_format,
        })
    }

    pub fn metal_bin(&self) -> &Path {
        &self.metal_bin
    }

    pub fn mlxcpp_bin(&self) -> &Path {
        &self.mlxcpp_bin
    }

    pub fn shapes(&self) -> &[Q4LinearShape] {
        &self.shapes
    }

    pub fn batches(&self) -> &[usize] {
        &self.batches
    }

    pub fn warmup_iters(&self) -> usize {
        self.warmup_iters
    }

    pub fn measure_iters(&self) -> usize {
        self.measure_iters
    }

    pub fn output_format(&self) -> BenchOutputFormat {
        self.output_format
    }
}

pub fn operator_compare_usage() -> &'static str {
    "usage: operator_compare [--metal-bin PATH] [--mlxcpp-bin PATH] [--shape qwen35_hidden|qwen35_mlp_up|qwen35_mlp_down]... [--batch N[,N...]]... [--warmup N] [--iters N] [--format line|json]"
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OperatorComparisonRow {
    shape_name: String,
    batch: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
    metal_mean_us: f64,
    metal_p50_us: f64,
    mlxcpp_mean_us: f64,
    mlxcpp_p50_us: f64,
    metal_speedup_vs_mlxcpp: f64,
    metal_gflops: Option<f64>,
    mlxcpp_gflops: Option<f64>,
}

impl OperatorComparisonRow {
    pub fn shape_name(&self) -> &str {
        &self.shape_name
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn metal_p50_us(&self) -> f64 {
        self.metal_p50_us
    }

    pub fn mlxcpp_p50_us(&self) -> f64 {
        self.mlxcpp_p50_us
    }

    pub fn metal_speedup_vs_mlxcpp(&self) -> f64 {
        self.metal_speedup_vs_mlxcpp
    }

    pub fn to_json_line(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            RuntimeError::new(format!("failed to serialize compare row: {error}")).into()
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "shape_name={} batch={} in_features={} out_features={} group_size={} metal_p50_us={:.3} mlxcpp_p50_us={:.3} metal_speedup_vs_mlxcpp={:.3} metal_gflops={} mlxcpp_gflops={}",
            self.shape_name,
            self.batch,
            self.in_features,
            self.out_features,
            self.group_size,
            self.metal_p50_us,
            self.mlxcpp_p50_us,
            self.metal_speedup_vs_mlxcpp,
            format_optional_f64(self.metal_gflops),
            format_optional_f64(self.mlxcpp_gflops)
        )
    }
}

pub fn compare_operator_records(
    metal: &BenchResultRecord,
    mlxcpp: &BenchResultRecord,
) -> Result<OperatorComparisonRow> {
    if metal.backend() != METAL_BACKEND_ID {
        return Err(RuntimeError::new(format!(
            "expected metal backend {METAL_BACKEND_ID}, got {}",
            metal.backend()
        ))
        .into());
    }
    if mlxcpp.backend() != MLXCPP_NAX_BACKEND_ID {
        return Err(RuntimeError::new(format!(
            "expected MLX C++ backend {MLXCPP_NAX_BACKEND_ID}, got {}",
            mlxcpp.backend()
        ))
        .into());
    }
    if metal.op() != mlxcpp.op()
        || metal.shape_name() != mlxcpp.shape_name()
        || metal.batch() != mlxcpp.batch()
        || metal.in_features() != mlxcpp.in_features()
        || metal.out_features() != mlxcpp.out_features()
        || metal.group_size() != mlxcpp.group_size()
    {
        return Err(
            RuntimeError::new("cannot compare records with different operator shapes").into(),
        );
    }
    if metal.latency_us().p50 <= 0.0 || mlxcpp.latency_us().p50 <= 0.0 {
        return Err(RuntimeError::new("cannot compare non-positive p50 latency").into());
    }

    Ok(OperatorComparisonRow {
        shape_name: metal.shape_name().to_string(),
        batch: metal.batch(),
        in_features: metal.in_features(),
        out_features: metal.out_features(),
        group_size: metal.group_size(),
        metal_mean_us: metal.latency_us().mean,
        metal_p50_us: metal.latency_us().p50,
        mlxcpp_mean_us: mlxcpp.latency_us().mean,
        mlxcpp_p50_us: mlxcpp.latency_us().p50,
        metal_speedup_vs_mlxcpp: mlxcpp.latency_us().p50 / metal.latency_us().p50,
        metal_gflops: metal.gflops(),
        mlxcpp_gflops: mlxcpp.gflops(),
    })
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

fn parse_usize_list(value: String, name: &str) -> Result<Vec<usize>> {
    value
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| parse_usize(part.to_string(), name))
        .collect()
}

fn format_optional_f64(value: Option<f64>) -> String {
    value.map_or_else(|| "null".to_string(), |value| format!("{value:.3}"))
}
