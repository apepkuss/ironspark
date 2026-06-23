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
pub const CURRENT_METAL_Q4_LINEAR_OUT_TILE: usize = 4;
pub const CURRENT_METAL_Q4_LINEAR_THREADGROUP_CAP: usize = 256;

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

/// Static load/store attribution for the current correctness-first Metal q4
/// linear kernel. These byte counts model inner-loop global memory operations
/// from the kernel topology; they are not hardware counter measurements.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Q4LinearMetalAttribution {
    shape_name: String,
    batch: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
    groups_per_row: usize,
    out_tile: usize,
    out_tile_count: usize,
    threadgroups: usize,
    threads_per_threadgroup: usize,
    reduction_steps: usize,
    barriers_per_threadgroup: usize,
    logical_workload_bytes: u64,
    kernel_input_load_bytes: u64,
    kernel_qweight_load_bytes: u64,
    kernel_qmetadata_load_bytes: u64,
    kernel_output_store_bytes: u64,
    kernel_global_memory_bytes: u64,
}

impl Q4LinearMetalAttribution {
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

    pub fn groups_per_row(&self) -> usize {
        self.groups_per_row
    }

    pub fn out_tile(&self) -> usize {
        self.out_tile
    }

    pub fn out_tile_count(&self) -> usize {
        self.out_tile_count
    }

    pub fn threadgroups(&self) -> usize {
        self.threadgroups
    }

    pub fn threads_per_threadgroup(&self) -> usize {
        self.threads_per_threadgroup
    }

    pub fn reduction_steps(&self) -> usize {
        self.reduction_steps
    }

    pub fn barriers_per_threadgroup(&self) -> usize {
        self.barriers_per_threadgroup
    }

    pub fn logical_workload_bytes(&self) -> u64 {
        self.logical_workload_bytes
    }

    pub fn kernel_input_load_bytes(&self) -> u64 {
        self.kernel_input_load_bytes
    }

    pub fn kernel_qweight_load_bytes(&self) -> u64 {
        self.kernel_qweight_load_bytes
    }

    pub fn kernel_qmetadata_load_bytes(&self) -> u64 {
        self.kernel_qmetadata_load_bytes
    }

    pub fn kernel_output_store_bytes(&self) -> u64 {
        self.kernel_output_store_bytes
    }

    pub fn kernel_global_memory_bytes(&self) -> u64 {
        self.kernel_global_memory_bytes
    }

    pub fn input_tile_reread_factor(&self) -> f64 {
        let logical_input_bytes = self.batch * self.in_features * std::mem::size_of::<f32>();
        ratio(self.kernel_input_load_bytes, logical_input_bytes as u64)
    }

    pub fn qweight_packed_load_factor(&self) -> f64 {
        let logical_qweight_bytes = self.out_features * self.in_features / 2;
        ratio(self.kernel_qweight_load_bytes, logical_qweight_bytes as u64)
    }

    pub fn qmetadata_load_factor(&self) -> f64 {
        let logical_qmetadata_bytes =
            2 * self.out_features * self.groups_per_row * std::mem::size_of::<f32>();
        ratio(
            self.kernel_qmetadata_load_bytes,
            logical_qmetadata_bytes as u64,
        )
    }

    pub fn kernel_to_workload_bytes_factor(&self) -> f64 {
        ratio(self.kernel_global_memory_bytes, self.logical_workload_bytes)
    }
}

pub fn estimate_current_metal_q4_linear_attribution(
    shape: Q4LinearShape,
    batch_size: usize,
) -> Result<Q4LinearMetalAttribution> {
    estimate_current_metal_q4_linear_attribution_from_parts(
        shape.name(),
        batch_size,
        shape.in_features(),
        shape.out_features(),
        shape.group_size(),
    )
}

fn estimate_current_metal_q4_linear_attribution_from_parts(
    shape_name: &str,
    batch_size: usize,
    in_features: usize,
    out_features: usize,
    group_size: usize,
) -> Result<Q4LinearMetalAttribution> {
    if batch_size == 0 {
        return Err(RuntimeError::new("q4_linear attribution batch must be > 0").into());
    }
    if group_size == 0 || !in_features.is_multiple_of(group_size) {
        return Err(RuntimeError::new("q4_linear attribution group metadata is invalid").into());
    }

    let groups_per_row = in_features / group_size;
    let out_tile = CURRENT_METAL_Q4_LINEAR_OUT_TILE;
    let out_tile_count = out_features.div_ceil(out_tile);
    let threadgroups = checked_mul(batch_size, out_tile_count, "q4_linear threadgroups")?;
    let threads_per_threadgroup = current_metal_q4_linear_threads_per_threadgroup(in_features);
    let reduction_steps = log2_power_of_two(threads_per_threadgroup);
    let barriers_per_threadgroup = reduction_steps + 1;
    let logical_workload_bytes =
        q4_linear_workload(batch_size, in_features, out_features, group_size)
            .bytes_per_iter()
            .ok_or_else(|| RuntimeError::new("q4_linear workload bytes are unavailable"))?;

    let f32_bytes = std::mem::size_of::<f32>() as u64;
    let input_loads = checked_mul(threadgroups, in_features, "q4_linear input load count")?;
    let qvalue_loads = checked_mul(
        checked_mul(batch_size, out_features, "q4_linear qweight rows")?,
        in_features,
        "q4_linear qweight load count",
    )?;
    let qmetadata_loads = qvalue_loads;
    let output_stores = checked_mul(batch_size, out_features, "q4_linear output stores")?;

    let kernel_input_load_bytes = input_loads as u64 * f32_bytes;
    let kernel_qweight_load_bytes = qvalue_loads as u64;
    let kernel_qmetadata_load_bytes = qmetadata_loads as u64 * 2 * f32_bytes;
    let kernel_output_store_bytes = output_stores as u64 * f32_bytes;
    let kernel_global_memory_bytes = kernel_input_load_bytes
        + kernel_qweight_load_bytes
        + kernel_qmetadata_load_bytes
        + kernel_output_store_bytes;

    Ok(Q4LinearMetalAttribution {
        shape_name: shape_name.to_string(),
        batch: batch_size,
        in_features,
        out_features,
        group_size,
        groups_per_row,
        out_tile,
        out_tile_count,
        threadgroups,
        threads_per_threadgroup,
        reduction_steps,
        barriers_per_threadgroup,
        logical_workload_bytes,
        kernel_input_load_bytes,
        kernel_qweight_load_bytes,
        kernel_qmetadata_load_bytes,
        kernel_output_store_bytes,
        kernel_global_memory_bytes,
    })
}

fn current_metal_q4_linear_threads_per_threadgroup(in_features: usize) -> usize {
    let limit = in_features.min(CURRENT_METAL_Q4_LINEAR_THREADGROUP_CAP);
    if limit == 0 {
        return 1;
    }

    let mut width = 1;
    while (width << 1) <= limit {
        width <<= 1;
    }
    width
}

fn log2_power_of_two(value: usize) -> usize {
    debug_assert!(value.is_power_of_two());
    let mut steps = 0;
    let mut current = value;
    while current > 1 {
        current >>= 1;
        steps += 1;
    }
    steps
}

fn checked_mul(lhs: usize, rhs: usize, name: &str) -> Result<usize> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| RuntimeError::new(format!("{name} overflows usize")).into())
}

fn ratio(lhs: u64, rhs: u64) -> f64 {
    if rhs == 0 {
        return f64::INFINITY;
    }
    lhs as f64 / rhs as f64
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
    metal_attribution: Q4LinearMetalAttribution,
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

    pub fn metal_attribution(&self) -> &Q4LinearMetalAttribution {
        &self.metal_attribution
    }

    pub fn to_json_line(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            RuntimeError::new(format!("failed to serialize compare row: {error}")).into()
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "shape_name={} batch={} in_features={} out_features={} group_size={} metal_p50_us={:.3} mlxcpp_p50_us={:.3} metal_speedup_vs_mlxcpp={:.3} metal_gflops={} mlxcpp_gflops={} metal_threadgroups={} metal_threads_per_threadgroup={} metal_kernel_bytes_x_workload={:.3} metal_input_reread_x={:.3} metal_qweight_load_x={:.3} metal_qmetadata_load_x={:.3}",
            self.shape_name,
            self.batch,
            self.in_features,
            self.out_features,
            self.group_size,
            self.metal_p50_us,
            self.mlxcpp_p50_us,
            self.metal_speedup_vs_mlxcpp,
            format_optional_f64(self.metal_gflops),
            format_optional_f64(self.mlxcpp_gflops),
            self.metal_attribution.threadgroups(),
            self.metal_attribution.threads_per_threadgroup(),
            self.metal_attribution.kernel_to_workload_bytes_factor(),
            self.metal_attribution.input_tile_reread_factor(),
            self.metal_attribution.qweight_packed_load_factor(),
            self.metal_attribution.qmetadata_load_factor()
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

    let metal_attribution = estimate_current_metal_q4_linear_attribution_from_parts(
        metal.shape_name(),
        metal.batch(),
        metal.in_features(),
        metal.out_features(),
        metal.group_size(),
    )?;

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
        metal_attribution,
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
