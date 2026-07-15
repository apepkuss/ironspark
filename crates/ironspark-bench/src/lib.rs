//! Cross-backend benchmark tooling for ironspark.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use ironspark_qwen::generation::QwenMlxMetalSessionAllocationReport;
use ironspark_runtime::bench::{BenchConfig, BenchResult, WorkloadEstimate};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;
use serde::{Deserialize, Serialize};

pub const METAL_BACKEND_ID: &str = "metal-ironspark";
pub const MLXCPP_NAX_BACKEND_ID: &str = "mlxcpp-nax";
pub const Q4_LINEAR_OP: &str = "q4_linear";
pub const QWEN_FULL_ATTENTION_LAYER_OP: &str = "qwen_full_attention_layer";
pub const QWEN_FULL_ATTENTION_BLOCK_OP: &str = "qwen_full_attention_block";
pub const QWEN_SESSION_OP: &str = "qwen_session";
pub const QWEN_MIXED_SESSION_OP: &str = "qwen_mixed_session";
pub const QWEN35_Q4_GROUP_SIZE: usize = 64;
pub const QWEN35_HIDDEN_SIZE: usize = 2560;
pub const QWEN35_INTERMEDIATE_SIZE: usize = 9216;
pub const QWEN35_ATTENTION_HEADS: usize = 16;
pub const QWEN35_KV_HEADS: usize = 4;
pub const QWEN35_HEAD_DIM: usize = 256;
pub const QWEN35_ROTARY_DIM: usize = 64;
pub const QWEN35_ROPE_THETA: f32 = 10_000_000.0;
pub const CURRENT_METAL_Q4_LINEAR_OUT_TILE: usize = 16;
pub const CURRENT_METAL_Q4_LINEAR_SIMDGROUPS_PER_THREADGROUP: usize = 4;
pub const CURRENT_METAL_Q4_LINEAR_THREADS_PER_THREADGROUP: usize = 128;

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
pub enum MetalQ4Kernel {
    Optimized,
    Baseline,
    QmvFast,
    QmvFastB2,
    QmvFastB4,
    QmvFastSplitK3,
    QmvFastSplitK5,
    QmvFastSplitK6,
}

impl MetalQ4Kernel {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "optimized" => Ok(Self::Optimized),
            "baseline" => Ok(Self::Baseline),
            "qmv-fast" => Ok(Self::QmvFast),
            "qmv-fast-b2" => Ok(Self::QmvFastB2),
            "qmv-fast-b4" => Ok(Self::QmvFastB4),
            "qmv-fast-splitk3" => Ok(Self::QmvFastSplitK3),
            "qmv-fast-splitk5" => Ok(Self::QmvFastSplitK5),
            "qmv-fast-splitk6" => Ok(Self::QmvFastSplitK6),
            _ => Err(RuntimeError::new(format!(
                "unknown Metal q4 kernel {value}; expected optimized, baseline, qmv-fast, qmv-fast-b2, qmv-fast-b4, qmv-fast-splitk3, qmv-fast-splitk5, or qmv-fast-splitk6"
            ))
            .into()),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Optimized => "optimized",
            Self::Baseline => "baseline",
            Self::QmvFast => "qmv-fast",
            Self::QmvFastB2 => "qmv-fast-b2",
            Self::QmvFastB4 => "qmv-fast-b4",
            Self::QmvFastSplitK3 => "qmv-fast-splitk3",
            Self::QmvFastSplitK5 => "qmv-fast-splitk5",
            Self::QmvFastSplitK6 => "qmv-fast-splitk6",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseMetalOperator {
    All,
    RmsNorm,
    Rope,
    CausalAttention,
    CausalAttentionF16,
    CausalAttentionF16FromF32,
    CausalAttentionF16Native,
    CausalAttentionF16Flash,
    DecodeAttention,
    DecodeAttentionCached,
    SiluMul,
    Add,
}

impl DenseMetalOperator {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "all" => Ok(Self::All),
            "rms-norm" => Ok(Self::RmsNorm),
            "rope" => Ok(Self::Rope),
            "causal-attention" => Ok(Self::CausalAttention),
            "causal-attention-f16" => Ok(Self::CausalAttentionF16),
            "causal-attention-f16-from-f32" => Ok(Self::CausalAttentionF16FromF32),
            "causal-attention-f16-native" => Ok(Self::CausalAttentionF16Native),
            "causal-attention-f16-flash" => Ok(Self::CausalAttentionF16Flash),
            "decode-attention" => Ok(Self::DecodeAttention),
            "decode-attention-cached" => Ok(Self::DecodeAttentionCached),
            "silu-mul" => Ok(Self::SiluMul),
            "add" => Ok(Self::Add),
            _ => Err(RuntimeError::new(format!(
                "unknown dense Metal operator {value}; expected all, rms-norm, rope, causal-attention, causal-attention-f16, causal-attention-f16-from-f32, causal-attention-f16-native, causal-attention-f16-flash, decode-attention, decode-attention-cached, silu-mul, or add"
            ))
            .into()),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::RmsNorm => "rms-norm",
            Self::Rope => "rope",
            Self::CausalAttention => "causal-attention",
            Self::CausalAttentionF16 => "causal-attention-f16",
            Self::CausalAttentionF16FromF32 => "causal-attention-f16-from-f32",
            Self::CausalAttentionF16Native => "causal-attention-f16-native",
            Self::CausalAttentionF16Flash => "causal-attention-f16-flash",
            Self::DecodeAttention => "decode-attention",
            Self::DecodeAttentionCached => "decode-attention-cached",
            Self::SiluMul => "silu-mul",
            Self::Add => "add",
        }
    }

    pub fn selected_ops(self) -> Vec<Self> {
        match self {
            Self::All => vec![
                Self::RmsNorm,
                Self::Rope,
                Self::CausalAttention,
                Self::CausalAttentionF16,
                Self::CausalAttentionF16FromF32,
                Self::CausalAttentionF16Native,
                Self::CausalAttentionF16Flash,
                Self::DecodeAttention,
                Self::DecodeAttentionCached,
                Self::SiluMul,
                Self::Add,
            ],
            operator => vec![operator],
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
    kernel: MetalQ4Kernel,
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
        let mut kernel = MetalQ4Kernel::Optimized;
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
                "--kernel" => {
                    kernel = MetalQ4Kernel::parse(&next_value(&mut args, "--kernel")?)?;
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
            kernel,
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

    pub fn kernel(&self) -> MetalQ4Kernel {
        self.kernel
    }

    pub fn bench_config(&self) -> BenchConfig {
        self.bench_config
    }

    pub fn output_format(&self) -> BenchOutputFormat {
        self.output_format
    }
}

pub fn metal_operator_bench_usage() -> &'static str {
    "usage: metal_operator_bench [--op q4_linear] [--shape qwen35_hidden|qwen35_mlp_up|qwen35_mlp_down] [--batch N] [--kernel optimized|baseline|qmv-fast|qmv-fast-b2|qmv-fast-b4|qmv-fast-splitk3|qmv-fast-splitk5|qmv-fast-splitk6] [--warmup N] [--iters N] [--format line|json]"
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DenseOperatorBenchOptions {
    op: DenseMetalOperator,
    seq_len: usize,
    kv_len: usize,
    bench_config: BenchConfig,
    output_format: BenchOutputFormat,
}

impl DenseOperatorBenchOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut op = DenseMetalOperator::All;
        let mut seq_len = 4_usize;
        let mut kv_len = 128_usize;
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;

        let mut args = args.into_iter();
        let _program = args.next();
        while let Some(arg) = args.next() {
            let arg = arg.as_ref().to_string_lossy();
            match arg.as_ref() {
                "--op" => {
                    op = DenseMetalOperator::parse(&next_value(&mut args, "--op")?)?;
                }
                "--seq-len" => {
                    seq_len = parse_usize(next_value(&mut args, "--seq-len")?, "seq-len")?;
                }
                "--kv-len" => {
                    kv_len = parse_usize(next_value(&mut args, "--kv-len")?, "kv-len")?;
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
                    return Err(RuntimeError::new(dense_operator_bench_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown metal_dense_operator_bench argument {arg}"
                    ))
                    .into());
                }
            }
        }

        if seq_len == 0 {
            return Err(RuntimeError::new("metal_dense_operator_bench seq-len must be > 0").into());
        }
        if kv_len == 0 {
            return Err(RuntimeError::new("metal_dense_operator_bench kv-len must be > 0").into());
        }
        if measure_iters == 0 {
            return Err(RuntimeError::new("metal_dense_operator_bench iters must be > 0").into());
        }

        Ok(Self {
            op,
            seq_len,
            kv_len,
            bench_config: BenchConfig::new(warmup_iters, measure_iters),
            output_format,
        })
    }

    pub fn op(&self) -> DenseMetalOperator {
        self.op
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    pub fn bench_config(&self) -> BenchConfig {
        self.bench_config
    }

    pub fn output_format(&self) -> BenchOutputFormat {
        self.output_format
    }
}

pub fn dense_operator_bench_usage() -> &'static str {
    "usage: metal_dense_operator_bench [--op all|rms-norm|rope|causal-attention|causal-attention-f16|causal-attention-f16-from-f32|causal-attention-f16-native|causal-attention-f16-flash|decode-attention|decode-attention-cached|silu-mul|add] [--seq-len N] [--kv-len N] [--warmup N] [--iters N] [--format line|json]"
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointQ4LinearBenchOptions {
    model_dir: PathBuf,
    tensor_name: String,
    batch_size: usize,
    kernel: MetalQ4Kernel,
    bench_config: BenchConfig,
    output_format: BenchOutputFormat,
}

impl CheckpointQ4LinearBenchOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut model_dir = None;
        let mut tensor_name = None;
        let mut batch_size = 1_usize;
        let mut kernel = MetalQ4Kernel::Optimized;
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;

        let mut args = args.into_iter();
        let _program = args.next();
        while let Some(arg) = args.next() {
            let arg = arg.as_ref().to_string_lossy();
            match arg.as_ref() {
                "--model-dir" => {
                    model_dir = Some(PathBuf::from(next_value(&mut args, "--model-dir")?));
                }
                "--tensor" => {
                    tensor_name = Some(next_value(&mut args, "--tensor")?);
                }
                "--batch" => {
                    batch_size = parse_usize(next_value(&mut args, "--batch")?, "batch")?;
                }
                "--kernel" => {
                    kernel = MetalQ4Kernel::parse(&next_value(&mut args, "--kernel")?)?;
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
                    return Err(RuntimeError::new(checkpoint_q4_linear_bench_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown checkpoint_q4_linear_bench argument {arg}"
                    ))
                    .into());
                }
            }
        }

        let model_dir = model_dir
            .ok_or_else(|| RuntimeError::new("checkpoint_q4_linear_bench requires --model-dir"))?;
        let tensor_name = tensor_name
            .ok_or_else(|| RuntimeError::new("checkpoint_q4_linear_bench requires --tensor"))?;
        if batch_size == 0 {
            return Err(RuntimeError::new("checkpoint_q4_linear_bench batch must be > 0").into());
        }
        if measure_iters == 0 {
            return Err(RuntimeError::new("checkpoint_q4_linear_bench iters must be > 0").into());
        }

        Ok(Self {
            model_dir,
            tensor_name,
            batch_size,
            kernel,
            bench_config: BenchConfig::new(warmup_iters, measure_iters),
            output_format,
        })
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn tensor_name(&self) -> &str {
        &self.tensor_name
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn kernel(&self) -> MetalQ4Kernel {
        self.kernel
    }

    pub fn bench_config(&self) -> BenchConfig {
        self.bench_config
    }

    pub fn output_format(&self) -> BenchOutputFormat {
        self.output_format
    }
}

pub fn checkpoint_q4_linear_bench_usage() -> &'static str {
    "usage: checkpoint_q4_linear_bench [--model-dir PATH] [--tensor TENSOR_BASE_NAME] [--batch N] [--kernel optimized|baseline|qmv-fast|qmv-fast-b2|qmv-fast-b4|qmv-fast-splitk3|qmv-fast-splitk5|qmv-fast-splitk6] [--warmup N] [--iters N] [--format line|json]"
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

pub fn rms_norm_workload(rows: usize, hidden: usize) -> WorkloadEstimate {
    let elements = rows * hidden;
    let bytes = elements * std::mem::size_of::<f32>() * 4;
    let flops = elements * 5;
    WorkloadEstimate::new()
        .with_bytes_per_iter(bytes as u64)
        .with_flops_per_iter(flops as u64)
}

pub fn elementwise_workload(elements: usize, flops_per_element: usize) -> WorkloadEstimate {
    let bytes = elements * std::mem::size_of::<f32>() * 3;
    let flops = elements * flops_per_element;
    WorkloadEstimate::new()
        .with_bytes_per_iter(bytes as u64)
        .with_flops_per_iter(flops as u64)
}

pub fn rope_workload(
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

pub fn causal_attention_workload(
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

pub fn decode_attention_workload(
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

/// Static load/store attribution for the current default Metal qmv_fast q4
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
    let threads_per_threadgroup = CURRENT_METAL_Q4_LINEAR_THREADS_PER_THREADGROUP;
    let reduction_steps = log2_power_of_two(32);
    let barriers_per_threadgroup = 0;
    let logical_workload_bytes =
        q4_linear_workload(batch_size, in_features, out_features, group_size)
            .bytes_per_iter()
            .ok_or_else(|| RuntimeError::new("q4_linear workload bytes are unavailable"))?;

    let f32_bytes = std::mem::size_of::<f32>() as u64;
    let simdgroups = checked_mul(
        threadgroups,
        CURRENT_METAL_Q4_LINEAR_SIMDGROUPS_PER_THREADGROUP,
        "q4_linear simdgroups",
    )?;
    let input_loads = checked_mul(simdgroups, in_features, "q4_linear input load count")?;
    let qweight_nibbles = checked_mul(
        checked_mul(batch_size, out_features, "q4_linear qweight rows")?,
        in_features,
        "q4_linear qweight load count",
    )?;
    let qmetadata_values = checked_mul(
        checked_mul(
            batch_size,
            checked_mul(out_features, groups_per_row, "q4_linear metadata groups")?,
            "q4_linear batch metadata groups",
        )?,
        2 * CURRENT_METAL_Q4_LINEAR_SIMDGROUPS_PER_THREADGROUP,
        "q4_linear qmetadata load count",
    )?;
    let output_stores = checked_mul(batch_size, out_features, "q4_linear output stores")?;

    let kernel_input_load_bytes = input_loads as u64 * f32_bytes;
    let kernel_qweight_load_bytes = qweight_nibbles.div_ceil(2) as u64;
    let kernel_qmetadata_load_bytes = qmetadata_values as u64 * f32_bytes;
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DenseBenchResultRecord {
    backend: String,
    op: String,
    mode: String,
    shape: String,
    warmup: usize,
    iters: usize,
    latency_us: LatencyRecord,
    gbps: Option<f64>,
    gflops: Option<f64>,
}

impl DenseBenchResultRecord {
    pub fn from_runtime_result(backend: impl Into<String>, result: &BenchResult) -> Self {
        let stats = result.stats();
        Self {
            backend: backend.into(),
            op: result.op().to_string(),
            mode: result.mode().to_string(),
            shape: result.shape().to_string(),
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

    pub fn to_json_line(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            RuntimeError::new(format!("failed to serialize dense bench record: {error}")).into()
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "backend={} op={} mode={} shape={} warmup={} iters={} mean_us={:.3} min_us={:.3} p50_us={:.3} p95_us={:.3} max_us={:.3} gbps={} gflops={}",
            self.backend,
            self.op,
            self.mode,
            self.shape,
            self.warmup,
            self.iters,
            self.latency_us.mean,
            self.latency_us.min,
            self.latency_us.p50,
            self.latency_us.p95,
            self.latency_us.max,
            format_optional_f64(self.gbps),
            format_optional_f64(self.gflops),
        )
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerBenchResultRecord {
    backend: String,
    op: String,
    mode: String,
    shape: String,
    layer: usize,
    seq_len: usize,
    hidden_size: usize,
    warmup: usize,
    iters: usize,
    latency_us: LatencyRecord,
    gbps: Option<f64>,
    gflops: Option<f64>,
    #[serde(default)]
    output_checksum: Option<f64>,
    #[serde(default)]
    output_abs_checksum: Option<f64>,
}

impl LayerBenchResultRecord {
    pub fn from_runtime_result(
        backend: impl Into<String>,
        layer: usize,
        seq_len: usize,
        hidden_size: usize,
        result: &BenchResult,
    ) -> Self {
        let stats = result.stats();
        Self {
            backend: backend.into(),
            op: result.op().to_string(),
            mode: result.mode().to_string(),
            shape: result.shape().to_string(),
            layer,
            seq_len,
            hidden_size,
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
            output_checksum: None,
            output_abs_checksum: None,
        }
    }

    pub fn with_output_checksum(mut self, checksum: f64, abs_checksum: f64) -> Self {
        self.output_checksum = Some(checksum);
        self.output_abs_checksum = Some(abs_checksum);
        self
    }

    pub fn from_json_line(line: &str) -> Result<Self> {
        serde_json::from_str(line).map_err(|error| {
            RuntimeError::new(format!("failed to parse layer bench record JSON: {error}")).into()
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

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn warmup(&self) -> usize {
        self.warmup
    }

    pub fn iters(&self) -> usize {
        self.iters
    }

    pub fn latency_us(&self) -> LatencyRecord {
        self.latency_us
    }

    pub fn gbps(&self) -> Option<f64> {
        self.gbps
    }

    pub fn gflops(&self) -> Option<f64> {
        self.gflops
    }

    pub fn output_checksum(&self) -> Option<f64> {
        self.output_checksum
    }

    pub fn output_abs_checksum(&self) -> Option<f64> {
        self.output_abs_checksum
    }

    pub fn to_json_line(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            RuntimeError::new(format!("failed to serialize layer bench record: {error}")).into()
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "backend={} op={} mode={} shape={} layer={} seq_len={} hidden_size={} warmup={} iters={} mean_us={:.3} min_us={:.3} p50_us={:.3} p95_us={:.3} max_us={:.3} gbps={} gflops={} output_checksum={} output_abs_checksum={}",
            self.backend,
            self.op,
            self.mode,
            self.shape,
            self.layer,
            self.seq_len,
            self.hidden_size,
            self.warmup,
            self.iters,
            self.latency_us.mean,
            self.latency_us.min,
            self.latency_us.p50,
            self.latency_us.p95,
            self.latency_us.max,
            format_optional_f64(self.gbps),
            format_optional_f64(self.gflops),
            format_optional_f64(self.output_checksum),
            format_optional_f64(self.output_abs_checksum),
        )
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionBenchResultRecord {
    backend: String,
    op: String,
    mode: String,
    shape: String,
    full_layer: usize,
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    output_mode: String,
    warmup: usize,
    iters: usize,
    latency_us: LatencyRecord,
    gbps: Option<f64>,
    gflops: Option<f64>,
    #[serde(default)]
    output_checksum: Option<f64>,
    #[serde(default)]
    output_abs_checksum: Option<f64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionBenchTimingScope {
    StatelessPrefill,
    ReuseSession,
    DecodeOnly,
}

pub fn session_bench_timing_scope(mode: &str) -> Option<SessionBenchTimingScope> {
    match mode {
        "stateless_prefill" => Some(SessionBenchTimingScope::StatelessPrefill),
        "session_batched_prefill" | "session_prefill_decode" => {
            Some(SessionBenchTimingScope::ReuseSession)
        }
        "session_decode" => Some(SessionBenchTimingScope::DecodeOnly),
        _ => None,
    }
}

pub const MIXED_SESSION_BENCH_MODES: [&str; 4] = [
    "stateless_prefill",
    "session_batched_prefill",
    "session_decode",
    "session_prefill_decode",
];

pub fn default_mixed_session_bench_modes() -> Vec<String> {
    MIXED_SESSION_BENCH_MODES
        .iter()
        .map(|mode| (*mode).to_string())
        .collect()
}

impl SessionBenchResultRecord {
    pub fn from_runtime_result(
        backend: impl Into<String>,
        full_layer: usize,
        seq_len: usize,
        decode_len: usize,
        max_seq_len: usize,
        output_mode: impl Into<String>,
        result: &BenchResult,
    ) -> Self {
        let stats = result.stats();
        Self {
            backend: backend.into(),
            op: result.op().to_string(),
            mode: result.mode().to_string(),
            shape: result.shape().to_string(),
            full_layer,
            seq_len,
            decode_len,
            max_seq_len,
            output_mode: output_mode.into(),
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
            output_checksum: None,
            output_abs_checksum: None,
        }
    }

    pub fn with_output_checksum(mut self, checksum: f64, abs_checksum: f64) -> Self {
        self.output_checksum = Some(checksum);
        self.output_abs_checksum = Some(abs_checksum);
        self
    }

    pub fn from_json_line(line: &str) -> Result<Self> {
        serde_json::from_str(line).map_err(|error| {
            RuntimeError::new(format!(
                "failed to parse session bench record JSON: {error}"
            ))
            .into()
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

    pub fn full_layer(&self) -> usize {
        self.full_layer
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn decode_len(&self) -> usize {
        self.decode_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn output_mode(&self) -> &str {
        &self.output_mode
    }

    pub fn latency_us(&self) -> LatencyRecord {
        self.latency_us
    }

    pub fn gbps(&self) -> Option<f64> {
        self.gbps
    }

    pub fn gflops(&self) -> Option<f64> {
        self.gflops
    }

    pub fn output_checksum(&self) -> Option<f64> {
        self.output_checksum
    }

    pub fn output_abs_checksum(&self) -> Option<f64> {
        self.output_abs_checksum
    }

    pub fn to_json_line(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            RuntimeError::new(format!("failed to serialize session bench record: {error}")).into()
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "backend={} op={} mode={} shape={} full_layer={} seq_len={} decode_len={} max_seq_len={} output_mode={} warmup={} iters={} mean_us={:.3} min_us={:.3} p50_us={:.3} p95_us={:.3} max_us={:.3} gbps={} gflops={} output_checksum={} output_abs_checksum={}",
            self.backend,
            self.op,
            self.mode,
            self.shape,
            self.full_layer,
            self.seq_len,
            self.decode_len,
            self.max_seq_len,
            self.output_mode,
            self.warmup,
            self.iters,
            self.latency_us.mean,
            self.latency_us.min,
            self.latency_us.p50,
            self.latency_us.p95,
            self.latency_us.max,
            format_optional_f64(self.gbps),
            format_optional_f64(self.gflops),
            format_optional_f64(self.output_checksum),
            format_optional_f64(self.output_abs_checksum),
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MixedSessionBenchShape {
    layer_count: usize,
    layer_plan: String,
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    output_mode: String,
}

impl MixedSessionBenchShape {
    pub fn new(
        layer_count: usize,
        layer_plan: impl Into<String>,
        seq_len: usize,
        decode_len: usize,
        max_seq_len: usize,
        output_mode: impl Into<String>,
    ) -> Self {
        Self {
            layer_count,
            layer_plan: layer_plan.into(),
            seq_len,
            decode_len,
            max_seq_len,
            output_mode: output_mode.into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MixedSessionBenchResultRecord {
    backend: String,
    op: String,
    mode: String,
    shape: String,
    layer_count: usize,
    layer_plan: String,
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    output_mode: String,
    warmup: usize,
    iters: usize,
    latency_us: LatencyRecord,
    gbps: Option<f64>,
    gflops: Option<f64>,
    #[serde(default)]
    output_checksum: Option<f64>,
    #[serde(default)]
    output_abs_checksum: Option<f64>,
    #[serde(default)]
    session_allocation: Option<QwenMlxMetalSessionAllocationReport>,
    #[serde(default)]
    output_readback_bytes: Option<usize>,
}

impl MixedSessionBenchResultRecord {
    pub fn from_runtime_result(
        backend: impl Into<String>,
        shape: MixedSessionBenchShape,
        result: &BenchResult,
    ) -> Self {
        let stats = result.stats();
        Self {
            backend: backend.into(),
            op: result.op().to_string(),
            mode: result.mode().to_string(),
            shape: result.shape().to_string(),
            layer_count: shape.layer_count,
            layer_plan: shape.layer_plan,
            seq_len: shape.seq_len,
            decode_len: shape.decode_len,
            max_seq_len: shape.max_seq_len,
            output_mode: shape.output_mode,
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
            output_checksum: None,
            output_abs_checksum: None,
            session_allocation: None,
            output_readback_bytes: None,
        }
    }

    pub fn with_output_checksum(mut self, checksum: f64, abs_checksum: f64) -> Self {
        self.output_checksum = Some(checksum);
        self.output_abs_checksum = Some(abs_checksum);
        self
    }

    pub fn with_session_allocation(
        mut self,
        allocation: QwenMlxMetalSessionAllocationReport,
    ) -> Self {
        self.session_allocation = Some(allocation);
        self
    }

    pub fn with_output_readback_bytes(mut self, bytes: usize) -> Self {
        self.output_readback_bytes = Some(bytes);
        self
    }

    pub fn from_json_line(line: &str) -> Result<Self> {
        serde_json::from_str(line).map_err(|error| {
            RuntimeError::new(format!(
                "failed to parse mixed session bench record JSON: {error}"
            ))
            .into()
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

    pub fn layer_count(&self) -> usize {
        self.layer_count
    }

    pub fn layer_plan(&self) -> &str {
        &self.layer_plan
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn decode_len(&self) -> usize {
        self.decode_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn output_mode(&self) -> &str {
        &self.output_mode
    }

    pub fn latency_us(&self) -> LatencyRecord {
        self.latency_us
    }

    pub fn gflops(&self) -> Option<f64> {
        self.gflops
    }

    pub fn output_checksum(&self) -> Option<f64> {
        self.output_checksum
    }

    pub fn output_abs_checksum(&self) -> Option<f64> {
        self.output_abs_checksum
    }

    pub fn session_allocation(&self) -> Option<QwenMlxMetalSessionAllocationReport> {
        self.session_allocation
    }

    pub fn output_readback_bytes(&self) -> Option<usize> {
        self.output_readback_bytes
    }

    pub fn to_json_line(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            RuntimeError::new(format!(
                "failed to serialize mixed session bench record: {error}"
            ))
            .into()
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "backend={} op={} mode={} shape={} layer_count={} layer_plan={} seq_len={} decode_len={} max_seq_len={} output_mode={} warmup={} iters={} mean_us={:.3} min_us={:.3} p50_us={:.3} p95_us={:.3} max_us={:.3} gbps={} gflops={} output_checksum={} output_abs_checksum={} allocation_total_bytes={} allocation_model_weights_bytes={} allocation_full_kv_cache_bytes={} allocation_linear_state_cache_bytes={} allocation_prefill_scratch_bytes={} allocation_decode_scratch_bytes={} output_readback_bytes={}",
            self.backend,
            self.op,
            self.mode,
            self.shape,
            self.layer_count,
            self.layer_plan,
            self.seq_len,
            self.decode_len,
            self.max_seq_len,
            self.output_mode,
            self.warmup,
            self.iters,
            self.latency_us.mean,
            self.latency_us.min,
            self.latency_us.p50,
            self.latency_us.p95,
            self.latency_us.max,
            format_optional_f64(self.gbps),
            format_optional_f64(self.gflops),
            format_optional_f64(self.output_checksum),
            format_optional_f64(self.output_abs_checksum),
            format_optional_usize(self.session_allocation.map(|report| report.total_bytes())),
            format_optional_usize(self.session_allocation.map(|report| report.model_weights_bytes)),
            format_optional_usize(self.session_allocation.map(|report| report.full_kv_cache_bytes)),
            format_optional_usize(
                self.session_allocation
                    .map(|report| report.linear_state_cache_bytes),
            ),
            format_optional_usize(
                self.session_allocation
                    .map(|report| report.prefill_scratch_bytes),
            ),
            format_optional_usize(self.session_allocation.map(|report| report.decode_scratch_bytes)),
            format_optional_usize(self.output_readback_bytes),
        )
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
pub enum OperatorCompareOrder {
    MetalFirst,
    MlxcppFirst,
    Balanced,
}

impl OperatorCompareOrder {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "metal-first" => Ok(Self::MetalFirst),
            "mlx-first" => Ok(Self::MlxcppFirst),
            "balanced" => Ok(Self::Balanced),
            _ => Err(RuntimeError::new(format!(
                "unknown operator compare order {value}; expected metal-first, mlx-first, or balanced"
            ))
            .into()),
        }
    }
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
    order: OperatorCompareOrder,
    repeats: usize,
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
        let mut order = OperatorCompareOrder::MetalFirst;
        let mut repeats = 1_usize;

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
                "--order" => {
                    order = OperatorCompareOrder::parse(&next_value(&mut args, "--order")?)?;
                }
                "--repeats" => {
                    repeats = parse_usize(next_value(&mut args, "--repeats")?, "repeats")?;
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
        if repeats == 0 {
            return Err(RuntimeError::new("operator_compare repeats must be > 0").into());
        }

        Ok(Self {
            metal_bin,
            mlxcpp_bin,
            shapes,
            batches,
            warmup_iters,
            measure_iters,
            output_format,
            order,
            repeats,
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

    pub fn order(&self) -> &OperatorCompareOrder {
        &self.order
    }

    pub fn repeats(&self) -> usize {
        self.repeats
    }
}

pub fn operator_compare_usage() -> &'static str {
    "usage: operator_compare [--metal-bin PATH] [--mlxcpp-bin PATH] [--shape qwen35_hidden|qwen35_mlp_up|qwen35_mlp_down]... [--batch N[,N...]]... [--warmup N] [--iters N] [--format line|json] [--order metal-first|mlx-first|balanced] [--repeats N]"
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointOperatorCompareOptions {
    metal_bin: PathBuf,
    mlxcpp_bin: PathBuf,
    model_dir: PathBuf,
    tensors: Vec<String>,
    batches: Vec<usize>,
    warmup_iters: usize,
    measure_iters: usize,
    output_format: BenchOutputFormat,
    order: OperatorCompareOrder,
    repeats: usize,
}

impl CheckpointOperatorCompareOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut metal_bin = PathBuf::from("target/release/checkpoint_q4_linear_bench");
        let mut mlxcpp_bin = PathBuf::from("target/mlxcpp_operator_bench/mlxcpp_operator_bench");
        let mut model_dir = None;
        let mut tensors = Vec::new();
        let mut batches = Vec::new();
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;
        let mut order = OperatorCompareOrder::MetalFirst;
        let mut repeats = 1_usize;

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
                "--model-dir" => {
                    model_dir = Some(PathBuf::from(next_value(&mut args, "--model-dir")?));
                }
                "--tensor" => {
                    tensors.push(next_value(&mut args, "--tensor")?);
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
                "--order" => {
                    order = OperatorCompareOrder::parse(&next_value(&mut args, "--order")?)?;
                }
                "--repeats" => {
                    repeats = parse_usize(next_value(&mut args, "--repeats")?, "repeats")?;
                }
                "--help" | "-h" => {
                    return Err(RuntimeError::new(checkpoint_operator_compare_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown checkpoint_operator_compare argument {arg}"
                    ))
                    .into());
                }
            }
        }

        let model_dir = model_dir
            .ok_or_else(|| RuntimeError::new("checkpoint_operator_compare requires --model-dir"))?;
        if tensors.is_empty() {
            return Err(RuntimeError::new(
                "checkpoint_operator_compare requires at least one --tensor",
            )
            .into());
        }
        if batches.is_empty() {
            batches = vec![1, 4];
        }
        if batches.contains(&0) {
            return Err(RuntimeError::new("checkpoint_operator_compare batch must be > 0").into());
        }
        if measure_iters == 0 {
            return Err(RuntimeError::new("checkpoint_operator_compare iters must be > 0").into());
        }
        if repeats == 0 {
            return Err(
                RuntimeError::new("checkpoint_operator_compare repeats must be > 0").into(),
            );
        }

        Ok(Self {
            metal_bin,
            mlxcpp_bin,
            model_dir,
            tensors,
            batches,
            warmup_iters,
            measure_iters,
            output_format,
            order,
            repeats,
        })
    }

    pub fn metal_bin(&self) -> &Path {
        &self.metal_bin
    }

    pub fn mlxcpp_bin(&self) -> &Path {
        &self.mlxcpp_bin
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn tensors(&self) -> &[String] {
        &self.tensors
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

    pub fn order(&self) -> &OperatorCompareOrder {
        &self.order
    }

    pub fn repeats(&self) -> usize {
        self.repeats
    }
}

pub fn checkpoint_operator_compare_usage() -> &'static str {
    "usage: checkpoint_operator_compare [--metal-bin PATH] [--mlxcpp-bin PATH] --model-dir PATH --tensor TENSOR_BASE_NAME... [--batch N[,N...]]... [--warmup N] [--iters N] [--format line|json] [--order metal-first|mlx-first|balanced] [--repeats N]"
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CheckpointLayerBenchSuite {
    Layer,
    PrefillOps,
    All,
}

impl CheckpointLayerBenchSuite {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "layer" => Ok(Self::Layer),
            "prefill-ops" => Ok(Self::PrefillOps),
            "all" => Ok(Self::All),
            _ => Err(RuntimeError::new(format!(
                "unknown checkpoint layer bench suite {value}; expected layer, prefill-ops, or all"
            ))
            .into()),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Layer => "layer",
            Self::PrefillOps => "prefill-ops",
            Self::All => "all",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointLayerBenchOptions {
    model_dir: PathBuf,
    suite: CheckpointLayerBenchSuite,
    layer: usize,
    seq_len: usize,
    bench_config: BenchConfig,
    output_format: BenchOutputFormat,
}

impl CheckpointLayerBenchOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut model_dir = None;
        let mut suite = CheckpointLayerBenchSuite::Layer;
        let mut layer = 3_usize;
        let mut seq_len = 2_usize;
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;

        let mut args = args.into_iter();
        let _program = args.next();
        while let Some(arg) = args.next() {
            let arg = arg.as_ref().to_string_lossy();
            match arg.as_ref() {
                "--model-dir" => {
                    model_dir = Some(PathBuf::from(next_value(&mut args, "--model-dir")?));
                }
                "--suite" => {
                    suite = CheckpointLayerBenchSuite::parse(&next_value(&mut args, "--suite")?)?;
                }
                "--layer" => {
                    layer = parse_usize(next_value(&mut args, "--layer")?, "layer")?;
                }
                "--seq-len" => {
                    seq_len = parse_usize(next_value(&mut args, "--seq-len")?, "seq-len")?;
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
                    return Err(RuntimeError::new(checkpoint_layer_bench_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown checkpoint_full_attention_layer_bench argument {arg}"
                    ))
                    .into());
                }
            }
        }

        let model_dir = model_dir.ok_or_else(|| {
            RuntimeError::new("checkpoint_full_attention_layer_bench requires --model-dir")
        })?;
        if seq_len == 0 {
            return Err(RuntimeError::new(
                "checkpoint_full_attention_layer_bench seq-len must be > 0",
            )
            .into());
        }
        if measure_iters == 0 {
            return Err(RuntimeError::new(
                "checkpoint_full_attention_layer_bench iters must be > 0",
            )
            .into());
        }

        Ok(Self {
            model_dir,
            suite,
            layer,
            seq_len,
            bench_config: BenchConfig::new(warmup_iters, measure_iters),
            output_format,
        })
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn suite(&self) -> CheckpointLayerBenchSuite {
        self.suite
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn bench_config(&self) -> BenchConfig {
        self.bench_config
    }

    pub fn output_format(&self) -> BenchOutputFormat {
        self.output_format
    }
}

pub fn checkpoint_layer_bench_usage() -> &'static str {
    "usage: checkpoint_full_attention_layer_bench --model-dir PATH [--suite layer|prefill-ops|all] [--layer N] [--seq-len N] [--warmup N] [--iters N] [--format line|json]"
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointLayerCompareOptions {
    metal_bin: PathBuf,
    mlxcpp_bin: PathBuf,
    model_dir: PathBuf,
    suite: CheckpointLayerBenchSuite,
    layers: Vec<usize>,
    seq_lens: Vec<usize>,
    warmup_iters: usize,
    measure_iters: usize,
    output_format: BenchOutputFormat,
    order: OperatorCompareOrder,
    repeats: usize,
}

impl CheckpointLayerCompareOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut metal_bin = PathBuf::from("target/release/checkpoint_full_attention_layer_bench");
        let mut mlxcpp_bin =
            PathBuf::from("target/mlxcpp_operator_bench/mlxcpp_full_attention_layer_bench");
        let mut model_dir = None;
        let mut suite = CheckpointLayerBenchSuite::Layer;
        let mut layers = Vec::new();
        let mut seq_lens = Vec::new();
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;
        let mut order = OperatorCompareOrder::MetalFirst;
        let mut repeats = 1_usize;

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
                "--model-dir" => {
                    model_dir = Some(PathBuf::from(next_value(&mut args, "--model-dir")?));
                }
                "--suite" => {
                    suite = CheckpointLayerBenchSuite::parse(&next_value(&mut args, "--suite")?)?;
                }
                "--layer" => {
                    layers.extend(parse_usize_list(
                        next_value(&mut args, "--layer")?,
                        "layer",
                    )?);
                }
                "--seq-len" => {
                    seq_lens.extend(parse_usize_list(
                        next_value(&mut args, "--seq-len")?,
                        "seq-len",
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
                "--order" => {
                    order = OperatorCompareOrder::parse(&next_value(&mut args, "--order")?)?;
                }
                "--repeats" => {
                    repeats = parse_usize(next_value(&mut args, "--repeats")?, "repeats")?;
                }
                "--help" | "-h" => {
                    return Err(RuntimeError::new(checkpoint_layer_compare_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown checkpoint_layer_compare argument {arg}"
                    ))
                    .into());
                }
            }
        }

        let model_dir = model_dir
            .ok_or_else(|| RuntimeError::new("checkpoint_layer_compare requires --model-dir"))?;
        if layers.is_empty() {
            layers.push(3);
        }
        if seq_lens.is_empty() {
            seq_lens.push(2);
        }
        if seq_lens.contains(&0) {
            return Err(RuntimeError::new("checkpoint_layer_compare seq-len must be > 0").into());
        }
        if measure_iters == 0 {
            return Err(RuntimeError::new("checkpoint_layer_compare iters must be > 0").into());
        }
        if repeats == 0 {
            return Err(RuntimeError::new("checkpoint_layer_compare repeats must be > 0").into());
        }

        Ok(Self {
            metal_bin,
            mlxcpp_bin,
            model_dir,
            suite,
            layers,
            seq_lens,
            warmup_iters,
            measure_iters,
            output_format,
            order,
            repeats,
        })
    }

    pub fn metal_bin(&self) -> &Path {
        &self.metal_bin
    }

    pub fn mlxcpp_bin(&self) -> &Path {
        &self.mlxcpp_bin
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn suite(&self) -> CheckpointLayerBenchSuite {
        self.suite
    }

    pub fn layers(&self) -> &[usize] {
        &self.layers
    }

    pub fn seq_lens(&self) -> &[usize] {
        &self.seq_lens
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

    pub fn order(&self) -> &OperatorCompareOrder {
        &self.order
    }

    pub fn repeats(&self) -> usize {
        self.repeats
    }
}

pub fn checkpoint_layer_compare_usage() -> &'static str {
    "usage: checkpoint_layer_compare [--metal-bin PATH] [--mlxcpp-bin PATH] --model-dir PATH [--suite layer|prefill-ops|all] [--layer N[,N...]]... [--seq-len N[,N...]]... [--warmup N] [--iters N] [--format line|json] [--order metal-first|mlx-first|balanced] [--repeats N]"
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointFullSessionBenchOptions {
    model_dir: PathBuf,
    full_layer: usize,
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    output_mode: String,
    bench_config: BenchConfig,
    output_format: BenchOutputFormat,
}

impl CheckpointFullSessionBenchOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut model_dir = None;
        let mut full_layer = 3_usize;
        let mut seq_len = 2_usize;
        let mut decode_len = 1_usize;
        let mut max_seq_len = 8_usize;
        let mut output_mode = "hidden".to_string();
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;

        let mut args = args.into_iter();
        let _program = args.next();
        while let Some(arg) = args.next() {
            let arg = arg.as_ref().to_string_lossy();
            match arg.as_ref() {
                "--model-dir" => {
                    model_dir = Some(PathBuf::from(next_value(&mut args, "--model-dir")?));
                }
                "--full-layer" => {
                    full_layer = parse_usize(next_value(&mut args, "--full-layer")?, "full-layer")?;
                }
                "--seq-len" => {
                    seq_len = parse_usize(next_value(&mut args, "--seq-len")?, "seq-len")?;
                }
                "--decode-len" => {
                    decode_len = parse_usize(next_value(&mut args, "--decode-len")?, "decode-len")?;
                }
                "--max-seq-len" => {
                    max_seq_len =
                        parse_usize(next_value(&mut args, "--max-seq-len")?, "max-seq-len")?;
                }
                "--output-mode" => {
                    output_mode =
                        parse_session_output_mode(&next_value(&mut args, "--output-mode")?)?;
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
                    return Err(RuntimeError::new(checkpoint_full_session_bench_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown checkpoint_full_session_bench argument {arg}"
                    ))
                    .into());
                }
            }
        }

        let model_dir = model_dir.ok_or_else(|| {
            RuntimeError::new("checkpoint_full_session_bench requires --model-dir")
        })?;
        validate_session_shape(seq_len, decode_len, max_seq_len, measure_iters)?;

        Ok(Self {
            model_dir,
            full_layer,
            seq_len,
            decode_len,
            max_seq_len,
            output_mode,
            bench_config: BenchConfig::new(warmup_iters, measure_iters),
            output_format,
        })
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn full_layer(&self) -> usize {
        self.full_layer
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn decode_len(&self) -> usize {
        self.decode_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn output_mode(&self) -> &str {
        &self.output_mode
    }

    pub fn bench_config(&self) -> BenchConfig {
        self.bench_config
    }

    pub fn output_format(&self) -> BenchOutputFormat {
        self.output_format
    }

    pub fn shape(&self) -> String {
        format!(
            "seq={} decode={} max_seq={} full{} output={}",
            self.seq_len, self.decode_len, self.max_seq_len, self.full_layer, self.output_mode
        )
    }
}

pub fn checkpoint_full_session_bench_usage() -> &'static str {
    "usage: checkpoint_full_session_bench --model-dir PATH [--full-layer N] [--seq-len N] [--decode-len N] [--max-seq-len N] [--output-mode hidden|last-logits|logits] [--warmup N] [--iters N] [--format line|json]"
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointMixedSessionBenchOptions {
    model_dir: PathBuf,
    layer_count: usize,
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    output_mode: String,
    modes: Vec<String>,
    release_prefill_scratch_before_decode: bool,
    bench_config: BenchConfig,
    output_format: BenchOutputFormat,
}

impl CheckpointMixedSessionBenchOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut model_dir = None;
        let mut layer_count = 4_usize;
        let mut seq_len = 2_usize;
        let mut decode_len = 1_usize;
        let mut max_seq_len = 8_usize;
        let mut output_mode = "hidden".to_string();
        let mut modes = Vec::new();
        let mut release_prefill_scratch_before_decode = false;
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;

        let mut args = args.into_iter();
        let _program = args.next();
        while let Some(arg) = args.next() {
            let arg = arg.as_ref().to_string_lossy();
            match arg.as_ref() {
                "--model-dir" => {
                    model_dir = Some(PathBuf::from(next_value(&mut args, "--model-dir")?));
                }
                "--layer-count" => {
                    layer_count =
                        parse_usize(next_value(&mut args, "--layer-count")?, "layer-count")?;
                }
                "--seq-len" => {
                    seq_len = parse_usize(next_value(&mut args, "--seq-len")?, "seq-len")?;
                }
                "--decode-len" => {
                    decode_len = parse_usize(next_value(&mut args, "--decode-len")?, "decode-len")?;
                }
                "--max-seq-len" => {
                    max_seq_len =
                        parse_usize(next_value(&mut args, "--max-seq-len")?, "max-seq-len")?;
                }
                "--output-mode" => {
                    output_mode =
                        parse_session_output_mode(&next_value(&mut args, "--output-mode")?)?;
                }
                "--mode" => {
                    modes.extend(parse_mixed_session_bench_modes(next_value(
                        &mut args, "--mode",
                    )?)?);
                }
                "--release-prefill-scratch-before-decode" => {
                    release_prefill_scratch_before_decode = true;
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
                    return Err(RuntimeError::new(checkpoint_mixed_session_bench_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown checkpoint_mixed_session_bench argument {arg}"
                    ))
                    .into());
                }
            }
        }

        let model_dir = model_dir.ok_or_else(|| {
            RuntimeError::new("checkpoint_mixed_session_bench requires --model-dir")
        })?;
        validate_layer_count(layer_count, "checkpoint_mixed_session_bench")?;
        validate_session_shape(seq_len, decode_len, max_seq_len, measure_iters)?;
        if modes.is_empty() {
            modes = default_mixed_session_bench_modes();
        }

        Ok(Self {
            model_dir,
            layer_count,
            seq_len,
            decode_len,
            max_seq_len,
            output_mode,
            modes,
            release_prefill_scratch_before_decode,
            bench_config: BenchConfig::new(warmup_iters, measure_iters),
            output_format,
        })
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn layer_count(&self) -> usize {
        self.layer_count
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn decode_len(&self) -> usize {
        self.decode_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn output_mode(&self) -> &str {
        &self.output_mode
    }

    pub fn modes(&self) -> &[String] {
        &self.modes
    }

    pub fn release_prefill_scratch_before_decode(&self) -> bool {
        self.release_prefill_scratch_before_decode
    }

    pub fn includes_mode(&self, mode: &str) -> bool {
        self.modes.iter().any(|candidate| candidate == mode)
    }

    pub fn bench_config(&self) -> BenchConfig {
        self.bench_config
    }

    pub fn output_format(&self) -> BenchOutputFormat {
        self.output_format
    }

    pub fn shape(&self, layer_plan: &str) -> String {
        let mut shape = format!(
            "seq={} decode={} max_seq={} layers={} plan={} output={}",
            self.seq_len,
            self.decode_len,
            self.max_seq_len,
            self.layer_count,
            layer_plan,
            self.output_mode
        );
        if self.release_prefill_scratch_before_decode {
            shape.push_str(" release_prefill_scratch_before_decode=true");
        }
        shape
    }
}

pub fn checkpoint_mixed_session_bench_usage() -> &'static str {
    "usage: checkpoint_mixed_session_bench --model-dir PATH [--layer-count N] [--seq-len N] [--decode-len N] [--max-seq-len N] [--output-mode hidden|last-logits|logits] [--mode MODE[,MODE...]] [--release-prefill-scratch-before-decode] [--warmup N] [--iters N] [--format line|json]"
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointFullSessionCompareOptions {
    metal_bin: PathBuf,
    mlxcpp_bin: PathBuf,
    model_dir: PathBuf,
    full_layers: Vec<usize>,
    seq_lens: Vec<usize>,
    decode_lens: Vec<usize>,
    max_seq_len: usize,
    output_mode: String,
    warmup_iters: usize,
    measure_iters: usize,
    output_format: BenchOutputFormat,
    order: OperatorCompareOrder,
    repeats: usize,
}

impl CheckpointFullSessionCompareOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut metal_bin = PathBuf::from("target/release/checkpoint_full_session_bench");
        let mut mlxcpp_bin =
            PathBuf::from("target/mlxcpp_operator_bench/mlxcpp_full_session_bench");
        let mut model_dir = None;
        let mut full_layers = Vec::new();
        let mut seq_lens = Vec::new();
        let mut decode_lens = Vec::new();
        let mut max_seq_len = 8_usize;
        let mut output_mode = "hidden".to_string();
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;
        let mut order = OperatorCompareOrder::MetalFirst;
        let mut repeats = 1_usize;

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
                "--model-dir" => {
                    model_dir = Some(PathBuf::from(next_value(&mut args, "--model-dir")?));
                }
                "--full-layer" => {
                    full_layers.extend(parse_usize_list(
                        next_value(&mut args, "--full-layer")?,
                        "full-layer",
                    )?);
                }
                "--seq-len" => {
                    seq_lens.extend(parse_usize_list(
                        next_value(&mut args, "--seq-len")?,
                        "seq-len",
                    )?);
                }
                "--decode-len" => {
                    decode_lens.extend(parse_usize_list(
                        next_value(&mut args, "--decode-len")?,
                        "decode-len",
                    )?);
                }
                "--max-seq-len" => {
                    max_seq_len =
                        parse_usize(next_value(&mut args, "--max-seq-len")?, "max-seq-len")?;
                }
                "--output-mode" => {
                    output_mode =
                        parse_session_output_mode(&next_value(&mut args, "--output-mode")?)?;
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
                "--order" => {
                    order = OperatorCompareOrder::parse(&next_value(&mut args, "--order")?)?;
                }
                "--repeats" => {
                    repeats = parse_usize(next_value(&mut args, "--repeats")?, "repeats")?;
                }
                "--help" | "-h" => {
                    return Err(RuntimeError::new(checkpoint_full_session_compare_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown checkpoint_full_session_compare argument {arg}"
                    ))
                    .into());
                }
            }
        }

        let model_dir = model_dir.ok_or_else(|| {
            RuntimeError::new("checkpoint_full_session_compare requires --model-dir")
        })?;
        if full_layers.is_empty() {
            full_layers.push(3);
        }
        if seq_lens.is_empty() {
            seq_lens.push(2);
        }
        if decode_lens.is_empty() {
            decode_lens.push(1);
        }
        if repeats == 0 {
            return Err(
                RuntimeError::new("checkpoint_full_session_compare repeats must be > 0").into(),
            );
        }
        for &seq_len in &seq_lens {
            for &decode_len in &decode_lens {
                validate_session_shape(seq_len, decode_len, max_seq_len, measure_iters)?;
            }
        }

        Ok(Self {
            metal_bin,
            mlxcpp_bin,
            model_dir,
            full_layers,
            seq_lens,
            decode_lens,
            max_seq_len,
            output_mode,
            warmup_iters,
            measure_iters,
            output_format,
            order,
            repeats,
        })
    }

    pub fn metal_bin(&self) -> &Path {
        &self.metal_bin
    }

    pub fn mlxcpp_bin(&self) -> &Path {
        &self.mlxcpp_bin
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn full_layers(&self) -> &[usize] {
        &self.full_layers
    }

    pub fn seq_lens(&self) -> &[usize] {
        &self.seq_lens
    }

    pub fn decode_lens(&self) -> &[usize] {
        &self.decode_lens
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn output_mode(&self) -> &str {
        &self.output_mode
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

    pub fn order(&self) -> &OperatorCompareOrder {
        &self.order
    }

    pub fn repeats(&self) -> usize {
        self.repeats
    }
}

pub fn checkpoint_full_session_compare_usage() -> &'static str {
    "usage: checkpoint_full_session_compare [--metal-bin PATH] [--mlxcpp-bin PATH] --model-dir PATH [--full-layer N[,N...]]... [--seq-len N[,N...]]... [--decode-len N[,N...]]... [--max-seq-len N] [--output-mode hidden|last-logits|logits] [--warmup N] [--iters N] [--format line|json] [--order metal-first|mlx-first|balanced] [--repeats N]"
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointMixedSessionCompareOptions {
    metal_bin: PathBuf,
    mlxcpp_bin: PathBuf,
    model_dir: PathBuf,
    layer_counts: Vec<usize>,
    seq_lens: Vec<usize>,
    decode_lens: Vec<usize>,
    max_seq_len: usize,
    output_mode: String,
    modes: Vec<String>,
    warmup_iters: usize,
    measure_iters: usize,
    output_format: BenchOutputFormat,
    order: OperatorCompareOrder,
    repeats: usize,
}

impl CheckpointMixedSessionCompareOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut metal_bin = PathBuf::from("target/release/checkpoint_mixed_session_bench");
        let mut mlxcpp_bin =
            PathBuf::from("target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench");
        let mut model_dir = None;
        let mut layer_counts = Vec::new();
        let mut seq_lens = Vec::new();
        let mut decode_lens = Vec::new();
        let mut max_seq_len = 8_usize;
        let mut output_mode = "hidden".to_string();
        let mut modes = Vec::new();
        let mut warmup_iters = DEFAULT_WARMUP_ITERS;
        let mut measure_iters = DEFAULT_MEASURE_ITERS;
        let mut output_format = BenchOutputFormat::Line;
        let mut order = OperatorCompareOrder::MetalFirst;
        let mut repeats = 1_usize;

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
                "--model-dir" => {
                    model_dir = Some(PathBuf::from(next_value(&mut args, "--model-dir")?));
                }
                "--layer-count" => {
                    layer_counts.extend(parse_usize_list(
                        next_value(&mut args, "--layer-count")?,
                        "layer-count",
                    )?);
                }
                "--seq-len" => {
                    seq_lens.extend(parse_usize_list(
                        next_value(&mut args, "--seq-len")?,
                        "seq-len",
                    )?);
                }
                "--decode-len" => {
                    decode_lens.extend(parse_usize_list(
                        next_value(&mut args, "--decode-len")?,
                        "decode-len",
                    )?);
                }
                "--max-seq-len" => {
                    max_seq_len =
                        parse_usize(next_value(&mut args, "--max-seq-len")?, "max-seq-len")?;
                }
                "--output-mode" => {
                    output_mode =
                        parse_session_output_mode(&next_value(&mut args, "--output-mode")?)?;
                }
                "--mode" => {
                    modes.extend(parse_mixed_session_bench_modes(next_value(
                        &mut args, "--mode",
                    )?)?);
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
                "--order" => {
                    order = OperatorCompareOrder::parse(&next_value(&mut args, "--order")?)?;
                }
                "--repeats" => {
                    repeats = parse_usize(next_value(&mut args, "--repeats")?, "repeats")?;
                }
                "--help" | "-h" => {
                    return Err(RuntimeError::new(checkpoint_mixed_session_compare_usage()).into());
                }
                _ => {
                    return Err(RuntimeError::new(format!(
                        "unknown checkpoint_mixed_session_compare argument {arg}"
                    ))
                    .into());
                }
            }
        }

        let model_dir = model_dir.ok_or_else(|| {
            RuntimeError::new("checkpoint_mixed_session_compare requires --model-dir")
        })?;
        if layer_counts.is_empty() {
            layer_counts.push(4);
        }
        if seq_lens.is_empty() {
            seq_lens.push(2);
        }
        if decode_lens.is_empty() {
            decode_lens.push(1);
        }
        if repeats == 0 {
            return Err(
                RuntimeError::new("checkpoint_mixed_session_compare repeats must be > 0").into(),
            );
        }
        for &layer_count in &layer_counts {
            validate_layer_count(layer_count, "checkpoint_mixed_session_compare")?;
        }
        for &seq_len in &seq_lens {
            for &decode_len in &decode_lens {
                validate_session_shape(seq_len, decode_len, max_seq_len, measure_iters)?;
            }
        }
        if modes.is_empty() {
            modes = default_mixed_session_bench_modes();
        }

        Ok(Self {
            metal_bin,
            mlxcpp_bin,
            model_dir,
            layer_counts,
            seq_lens,
            decode_lens,
            max_seq_len,
            output_mode,
            modes,
            warmup_iters,
            measure_iters,
            output_format,
            order,
            repeats,
        })
    }

    pub fn metal_bin(&self) -> &Path {
        &self.metal_bin
    }

    pub fn mlxcpp_bin(&self) -> &Path {
        &self.mlxcpp_bin
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn layer_counts(&self) -> &[usize] {
        &self.layer_counts
    }

    pub fn seq_lens(&self) -> &[usize] {
        &self.seq_lens
    }

    pub fn decode_lens(&self) -> &[usize] {
        &self.decode_lens
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn output_mode(&self) -> &str {
        &self.output_mode
    }

    pub fn modes(&self) -> &[String] {
        &self.modes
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

    pub fn order(&self) -> &OperatorCompareOrder {
        &self.order
    }

    pub fn repeats(&self) -> usize {
        self.repeats
    }
}

pub fn checkpoint_mixed_session_compare_usage() -> &'static str {
    "usage: checkpoint_mixed_session_compare [--metal-bin PATH] [--mlxcpp-bin PATH] --model-dir PATH [--layer-count N[,N...]]... [--seq-len N[,N...]]... [--decode-len N[,N...]]... [--max-seq-len N] [--output-mode hidden|last-logits|logits] [--mode MODE[,MODE...]] [--warmup N] [--iters N] [--format line|json] [--order metal-first|mlx-first|balanced] [--repeats N]"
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

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LayerComparisonRow {
    op: String,
    layer: usize,
    seq_len: usize,
    hidden_size: usize,
    metal_mode: String,
    mlxcpp_mode: String,
    metal_mean_us: f64,
    metal_p50_us: f64,
    mlxcpp_mean_us: f64,
    mlxcpp_p50_us: f64,
    metal_speedup_vs_mlxcpp: f64,
    metal_gflops: Option<f64>,
    mlxcpp_gflops: Option<f64>,
    output_checksum_abs_diff: Option<f64>,
}

impl LayerComparisonRow {
    pub fn op(&self) -> &str {
        &self.op
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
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
            RuntimeError::new(format!("failed to serialize layer compare row: {error}")).into()
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "op={} layer={} seq_len={} hidden_size={} metal_mode={} mlxcpp_mode={} metal_p50_us={:.3} mlxcpp_p50_us={:.3} metal_speedup_vs_mlxcpp={:.3} metal_gflops={} mlxcpp_gflops={} output_checksum_abs_diff={}",
            self.op,
            self.layer,
            self.seq_len,
            self.hidden_size,
            self.metal_mode,
            self.mlxcpp_mode,
            self.metal_p50_us,
            self.mlxcpp_p50_us,
            self.metal_speedup_vs_mlxcpp,
            format_optional_f64(self.metal_gflops),
            format_optional_f64(self.mlxcpp_gflops),
            format_optional_f64(self.output_checksum_abs_diff),
        )
    }
}

pub fn compare_layer_records(
    metal: &LayerBenchResultRecord,
    mlxcpp: &LayerBenchResultRecord,
) -> Result<LayerComparisonRow> {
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
        || metal.layer() != mlxcpp.layer()
        || metal.seq_len() != mlxcpp.seq_len()
        || metal.hidden_size() != mlxcpp.hidden_size()
    {
        return Err(RuntimeError::new("cannot compare records with different layer shapes").into());
    }
    if metal.latency_us().p50 <= 0.0 || mlxcpp.latency_us().p50 <= 0.0 {
        return Err(RuntimeError::new("cannot compare non-positive p50 latency").into());
    }
    let output_checksum_abs_diff = match (metal.output_checksum(), mlxcpp.output_checksum()) {
        (Some(metal_checksum), Some(mlxcpp_checksum)) => {
            let diff = (metal_checksum - mlxcpp_checksum).abs();
            let scale = metal
                .output_abs_checksum()
                .zip(mlxcpp.output_abs_checksum())
                .map_or(1.0, |(metal_abs, mlxcpp_abs)| {
                    metal_abs.max(mlxcpp_abs).max(1.0)
                });
            let tolerance = 1.0e-2_f64 * scale;
            if diff > tolerance {
                return Err(RuntimeError::new(format!(
                    "layer output checksum mismatch for op {} layer {} seq_len {}: metal={} mlxcpp={} diff={} tolerance={}",
                    metal.op(),
                    metal.layer(),
                    metal.seq_len(),
                    metal_checksum,
                    mlxcpp_checksum,
                    diff,
                    tolerance
                ))
                .into());
            }
            Some(diff)
        }
        _ => None,
    };

    Ok(LayerComparisonRow {
        op: metal.op().to_string(),
        layer: metal.layer(),
        seq_len: metal.seq_len(),
        hidden_size: metal.hidden_size(),
        metal_mode: metal.mode().to_string(),
        mlxcpp_mode: mlxcpp.mode().to_string(),
        metal_mean_us: metal.latency_us().mean,
        metal_p50_us: metal.latency_us().p50,
        mlxcpp_mean_us: mlxcpp.latency_us().mean,
        mlxcpp_p50_us: mlxcpp.latency_us().p50,
        metal_speedup_vs_mlxcpp: mlxcpp.latency_us().p50 / metal.latency_us().p50,
        metal_gflops: metal.gflops(),
        mlxcpp_gflops: mlxcpp.gflops(),
        output_checksum_abs_diff,
    })
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SessionComparisonRow {
    op: String,
    mode: String,
    full_layer: usize,
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    output_mode: String,
    metal_mean_us: f64,
    metal_p50_us: f64,
    mlxcpp_mean_us: f64,
    mlxcpp_p50_us: f64,
    metal_speedup_vs_mlxcpp: f64,
    metal_gflops: Option<f64>,
    mlxcpp_gflops: Option<f64>,
    output_checksum_abs_diff: Option<f64>,
}

impl SessionComparisonRow {
    pub fn mode(&self) -> &str {
        &self.mode
    }

    pub fn full_layer(&self) -> usize {
        self.full_layer
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn decode_len(&self) -> usize {
        self.decode_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn output_mode(&self) -> &str {
        &self.output_mode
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
            RuntimeError::new(format!("failed to serialize session compare row: {error}")).into()
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "op={} mode={} full_layer={} seq_len={} decode_len={} max_seq_len={} output_mode={} metal_p50_us={:.3} mlxcpp_p50_us={:.3} metal_speedup_vs_mlxcpp={:.3} metal_gflops={} mlxcpp_gflops={} output_checksum_abs_diff={}",
            self.op,
            self.mode,
            self.full_layer,
            self.seq_len,
            self.decode_len,
            self.max_seq_len,
            self.output_mode,
            self.metal_p50_us,
            self.mlxcpp_p50_us,
            self.metal_speedup_vs_mlxcpp,
            format_optional_f64(self.metal_gflops),
            format_optional_f64(self.mlxcpp_gflops),
            format_optional_f64(self.output_checksum_abs_diff),
        )
    }
}

pub fn compare_session_records(
    metal: &SessionBenchResultRecord,
    mlxcpp: &SessionBenchResultRecord,
) -> Result<SessionComparisonRow> {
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
        || metal.mode() != mlxcpp.mode()
        || metal.full_layer() != mlxcpp.full_layer()
        || metal.seq_len() != mlxcpp.seq_len()
        || metal.decode_len() != mlxcpp.decode_len()
        || metal.max_seq_len() != mlxcpp.max_seq_len()
        || metal.output_mode() != mlxcpp.output_mode()
    {
        return Err(
            RuntimeError::new("cannot compare records with different session shapes").into(),
        );
    }
    if metal.latency_us().p50 <= 0.0 || mlxcpp.latency_us().p50 <= 0.0 {
        return Err(RuntimeError::new("cannot compare non-positive p50 latency").into());
    }
    let output_checksum_abs_diff = match (metal.output_checksum(), mlxcpp.output_checksum()) {
        (Some(metal_checksum), Some(mlxcpp_checksum)) => {
            let diff = (metal_checksum - mlxcpp_checksum).abs();
            let scale = metal
                .output_abs_checksum()
                .zip(mlxcpp.output_abs_checksum())
                .map_or(1.0, |(metal_abs, mlxcpp_abs)| {
                    metal_abs.max(mlxcpp_abs).max(1.0)
                });
            let tolerance = 1.0e-2_f64 * scale;
            if diff > tolerance {
                return Err(RuntimeError::new(format!(
                    "session output checksum mismatch for mode {} full_layer {} seq_len {} decode_len {} output_mode {}: metal={} mlxcpp={} diff={} tolerance={}",
                    metal.mode(),
                    metal.full_layer(),
                    metal.seq_len(),
                    metal.decode_len(),
                    metal.output_mode(),
                    metal_checksum,
                    mlxcpp_checksum,
                    diff,
                    tolerance
                ))
                .into());
            }
            Some(diff)
        }
        _ => None,
    };

    Ok(SessionComparisonRow {
        op: metal.op().to_string(),
        mode: metal.mode().to_string(),
        full_layer: metal.full_layer(),
        seq_len: metal.seq_len(),
        decode_len: metal.decode_len(),
        max_seq_len: metal.max_seq_len(),
        output_mode: metal.output_mode().to_string(),
        metal_mean_us: metal.latency_us().mean,
        metal_p50_us: metal.latency_us().p50,
        mlxcpp_mean_us: mlxcpp.latency_us().mean,
        mlxcpp_p50_us: mlxcpp.latency_us().p50,
        metal_speedup_vs_mlxcpp: mlxcpp.latency_us().p50 / metal.latency_us().p50,
        metal_gflops: metal.gflops(),
        mlxcpp_gflops: mlxcpp.gflops(),
        output_checksum_abs_diff,
    })
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MixedSessionComparisonRow {
    op: String,
    mode: String,
    layer_count: usize,
    layer_plan: String,
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    output_mode: String,
    metal_mean_us: f64,
    metal_p50_us: f64,
    mlxcpp_mean_us: f64,
    mlxcpp_p50_us: f64,
    metal_speedup_vs_mlxcpp: f64,
    metal_gflops: Option<f64>,
    mlxcpp_gflops: Option<f64>,
    output_checksum_abs_diff: Option<f64>,
}

impl MixedSessionComparisonRow {
    pub fn mode(&self) -> &str {
        &self.mode
    }

    pub fn metal_speedup_vs_mlxcpp(&self) -> f64 {
        self.metal_speedup_vs_mlxcpp
    }

    pub fn to_json_line(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            RuntimeError::new(format!(
                "failed to serialize mixed session comparison row: {error}"
            ))
            .into()
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "op={} mode={} layer_count={} layer_plan={} seq_len={} decode_len={} max_seq_len={} output_mode={} metal_p50_us={:.3} mlxcpp_p50_us={:.3} metal_speedup_vs_mlxcpp={:.3} metal_gflops={} mlxcpp_gflops={} output_checksum_abs_diff={}",
            self.op,
            self.mode,
            self.layer_count,
            self.layer_plan,
            self.seq_len,
            self.decode_len,
            self.max_seq_len,
            self.output_mode,
            self.metal_p50_us,
            self.mlxcpp_p50_us,
            self.metal_speedup_vs_mlxcpp,
            format_optional_f64(self.metal_gflops),
            format_optional_f64(self.mlxcpp_gflops),
            format_optional_f64(self.output_checksum_abs_diff),
        )
    }
}

pub fn compare_mixed_session_records(
    metal: &MixedSessionBenchResultRecord,
    mlxcpp: &MixedSessionBenchResultRecord,
) -> Result<MixedSessionComparisonRow> {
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
        || metal.mode() != mlxcpp.mode()
        || metal.layer_count() != mlxcpp.layer_count()
        || metal.layer_plan() != mlxcpp.layer_plan()
        || metal.seq_len() != mlxcpp.seq_len()
        || metal.decode_len() != mlxcpp.decode_len()
        || metal.max_seq_len() != mlxcpp.max_seq_len()
        || metal.output_mode() != mlxcpp.output_mode()
    {
        return Err(RuntimeError::new(
            "cannot compare records with different mixed session shapes",
        )
        .into());
    }
    if metal.latency_us().p50 <= 0.0 || mlxcpp.latency_us().p50 <= 0.0 {
        return Err(RuntimeError::new("cannot compare non-positive p50 latency").into());
    }
    let output_checksum_abs_diff = match (metal.output_checksum(), mlxcpp.output_checksum()) {
        (Some(metal_checksum), Some(mlxcpp_checksum)) => {
            let diff = (metal_checksum - mlxcpp_checksum).abs();
            let scale = metal
                .output_abs_checksum()
                .zip(mlxcpp.output_abs_checksum())
                .map_or(1.0, |(metal_abs, mlxcpp_abs)| {
                    metal_abs.max(mlxcpp_abs).max(1.0)
                });
            let tolerance = 1.0e-2_f64 * scale;
            if diff > tolerance {
                return Err(RuntimeError::new(format!(
                    "mixed session output checksum mismatch for mode {} layer_count {} layer_plan {} seq_len {} decode_len {} output_mode {}: metal={} mlxcpp={} diff={} tolerance={}",
                    metal.mode(),
                    metal.layer_count(),
                    metal.layer_plan(),
                    metal.seq_len(),
                    metal.decode_len(),
                    metal.output_mode(),
                    metal_checksum,
                    mlxcpp_checksum,
                    diff,
                    tolerance
                ))
                .into());
            }
            Some(diff)
        }
        _ => None,
    };

    Ok(MixedSessionComparisonRow {
        op: metal.op().to_string(),
        mode: metal.mode().to_string(),
        layer_count: metal.layer_count(),
        layer_plan: metal.layer_plan().to_string(),
        seq_len: metal.seq_len(),
        decode_len: metal.decode_len(),
        max_seq_len: metal.max_seq_len(),
        output_mode: metal.output_mode().to_string(),
        metal_mean_us: metal.latency_us().mean,
        metal_p50_us: metal.latency_us().p50,
        mlxcpp_mean_us: mlxcpp.latency_us().mean,
        mlxcpp_p50_us: mlxcpp.latency_us().p50,
        metal_speedup_vs_mlxcpp: mlxcpp.latency_us().p50 / metal.latency_us().p50,
        metal_gflops: metal.gflops(),
        mlxcpp_gflops: mlxcpp.gflops(),
        output_checksum_abs_diff,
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

fn parse_session_output_mode(value: &str) -> Result<String> {
    match value {
        "hidden" | "last-logits" | "logits" => Ok(value.to_string()),
        _ => Err(RuntimeError::new(format!(
            "unknown session output mode {value}; expected hidden, last-logits, or logits"
        ))
        .into()),
    }
}

fn parse_mixed_session_bench_modes(value: String) -> Result<Vec<String>> {
    let modes = value
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(parse_mixed_session_bench_mode)
        .collect::<Result<Vec<_>>>()?;
    if modes.is_empty() {
        return Err(RuntimeError::new("mixed session mode list must not be empty").into());
    }
    Ok(modes)
}

fn parse_mixed_session_bench_mode(value: &str) -> Result<String> {
    if MIXED_SESSION_BENCH_MODES.contains(&value) {
        Ok(value.to_string())
    } else {
        Err(RuntimeError::new(format!(
            "unknown mixed session mode {value}; expected {}",
            MIXED_SESSION_BENCH_MODES.join(", ")
        ))
        .into())
    }
}

fn validate_session_shape(
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    measure_iters: usize,
) -> Result<()> {
    if seq_len == 0 {
        return Err(RuntimeError::new("checkpoint full session seq-len must be > 0").into());
    }
    if decode_len == 0 {
        return Err(RuntimeError::new("checkpoint full session decode-len must be > 0").into());
    }
    if measure_iters == 0 {
        return Err(RuntimeError::new("checkpoint full session iters must be > 0").into());
    }
    if seq_len + decode_len > max_seq_len {
        return Err(RuntimeError::new(format!(
            "checkpoint full session max-seq-len {max_seq_len} must be >= seq-len {seq_len} + decode-len {decode_len}"
        ))
        .into());
    }
    Ok(())
}

fn validate_layer_count(layer_count: usize, op: &str) -> Result<()> {
    if layer_count == 0 {
        return Err(RuntimeError::new(format!("{op} layer-count must be > 0")).into());
    }
    Ok(())
}

fn format_optional_f64(value: Option<f64>) -> String {
    value.map_or_else(|| "null".to_string(), |value| format!("{value:.3}"))
}

fn format_optional_usize(value: Option<usize>) -> String {
    value.map_or_else(|| "null".to_string(), |value| value.to_string())
}

#[cfg(test)]
mod tests {
    use ironspark_qwen::generation::QwenMlxMetalSessionAllocationReport;

    use super::{CheckpointMixedSessionBenchOptions, LatencyRecord, MixedSessionBenchResultRecord};

    #[test]
    fn mixed_session_line_output_includes_allocation_breakdown() {
        let record = MixedSessionBenchResultRecord {
            backend: "metal-ironspark".to_string(),
            op: "qwen_mixed_session".to_string(),
            mode: "session_batched_prefill".to_string(),
            shape: "seq=2 decode=1 max_seq=3 layers=1 plan=full output=hidden".to_string(),
            layer_count: 1,
            layer_plan: "full".to_string(),
            seq_len: 2,
            decode_len: 1,
            max_seq_len: 3,
            output_mode: "hidden".to_string(),
            warmup: 0,
            iters: 1,
            latency_us: LatencyRecord {
                mean: 1.0,
                min: 1.0,
                p50: 1.0,
                p95: 1.0,
                max: 1.0,
            },
            gbps: None,
            gflops: None,
            output_checksum: Some(0.0),
            output_abs_checksum: Some(1.0),
            session_allocation: Some(QwenMlxMetalSessionAllocationReport {
                model_weights_bytes: 10,
                full_kv_cache_bytes: 20,
                linear_state_cache_bytes: 30,
                prefill_scratch_bytes: 40,
                decode_scratch_bytes: 50,
            }),
            output_readback_bytes: Some(60),
        };

        let line = record.to_line();
        assert!(line.contains("allocation_total_bytes=150"));
        assert!(line.contains("allocation_model_weights_bytes=10"));
        assert!(line.contains("allocation_full_kv_cache_bytes=20"));
        assert!(line.contains("allocation_linear_state_cache_bytes=30"));
        assert!(line.contains("allocation_prefill_scratch_bytes=40"));
        assert!(line.contains("allocation_decode_scratch_bytes=50"));
        assert!(line.contains("output_readback_bytes=60"));
    }

    #[test]
    fn mixed_session_options_parse_prefill_scratch_release_flag() {
        let default = CheckpointMixedSessionBenchOptions::parse([
            "checkpoint_mixed_session_bench",
            "--model-dir",
            "/tmp/qwen",
        ])
        .expect("parse default mixed session options");
        assert!(!default.release_prefill_scratch_before_decode());
        assert_eq!(
            default.shape("linear,full"),
            "seq=2 decode=1 max_seq=8 layers=4 plan=linear,full output=hidden"
        );

        let parsed = CheckpointMixedSessionBenchOptions::parse([
            "checkpoint_mixed_session_bench",
            "--model-dir",
            "/tmp/qwen",
            "--release-prefill-scratch-before-decode",
        ])
        .expect("parse prefill scratch release flag");
        assert!(parsed.release_prefill_scratch_before_decode());
        assert_eq!(
            parsed.shape("linear,full"),
            "seq=2 decode=1 max_seq=8 layers=4 plan=linear,full output=hidden release_prefill_scratch_before_decode=true"
        );
    }
}
