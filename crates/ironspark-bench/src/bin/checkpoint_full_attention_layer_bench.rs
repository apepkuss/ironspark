use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use ironspark_bench::{
    checkpoint_layer_bench_usage, BenchOutputFormat, CheckpointLayerBenchOptions,
    LayerBenchResultRecord, METAL_BACKEND_ID, QWEN_FULL_ATTENTION_BLOCK_OP,
    QWEN_FULL_ATTENTION_LAYER_OP,
};
use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::forward::QwenFullAttentionConfig;
use ironspark_qwen::loader::{
    load_qwen_mlx_full_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_full_attention_layer_q4_from_shards, QwenMlxFullAttentionLayerDenseWeights,
    QwenMlxFullAttentionLayerQ4Weights, SafeTensorsShardSet,
};
use ironspark_runtime::backend::metal::{
    CausalAttentionF32Dispatch, MetalQ4AffineMatrix, MetalRuntime,
};
use ironspark_runtime::bench::{run_benchmark, BenchCase, WorkloadEstimate};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::tensor::Tensor;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", checkpoint_layer_bench_usage());
        return Ok(());
    }
    let options = CheckpointLayerBenchOptions::parse(args)?;
    let records = run_checkpoint_full_attention_layer_bench(&options)?;
    for record in records {
        match options.output_format() {
            BenchOutputFormat::Line => println!("{}", record.to_line()),
            BenchOutputFormat::Json => println!("{}", record.to_json_line()?),
        }
    }
    Ok(())
}

fn run_checkpoint_full_attention_layer_bench(
    options: &CheckpointLayerBenchOptions,
) -> Result<Vec<LayerBenchResultRecord>> {
    let model_dir = resolve_model_snapshot_dir(options.model_dir())?;
    let config = read_qwen_config(&model_dir)?;
    validate_full_attention_layer_kind(&config, options.layer())?;
    let attention_config = QwenFullAttentionConfig::from_text_config(&config.text_config)?;
    let shards =
        SafeTensorsShardSet::from_index_file(model_dir.join("model.safetensors.index.json"))?;
    let q4 = load_qwen_mlx_full_attention_layer_q4_from_shards(
        &shards,
        options.layer(),
        config.quantization.group_size,
        config.quantization.bits,
    )?;
    let dense =
        load_qwen_mlx_full_attention_layer_dense_weights_from_shards(&shards, options.layer())?;
    let input = deterministic_input(options.seq_len(), attention_config.hidden_size)?;
    let runtime = MetalRuntime::new()?;
    let weights = FullLayerBenchWeights::upload(&runtime, &q4, &dense, &attention_config)?;
    let input_tensor =
        runtime.tensor_from_f32_slice([options.seq_len(), attention_config.hidden_size], &input)?;
    let shape = layer_shape(
        options.layer(),
        options.seq_len(),
        attention_config.hidden_size,
    );
    let residual_checksum = checksum(
        &run_full_attention_residual(
            &runtime,
            &input_tensor,
            &weights,
            &attention_config,
            options.seq_len(),
        )?
        .read_f32()?,
    );
    let block_checksum = checksum(
        &run_full_attention_block(
            &runtime,
            &input_tensor,
            &weights,
            &attention_config,
            options.seq_len(),
        )?
        .read_f32()?,
    );

    let residual = run_benchmark(
        BenchCase::new(
            QWEN_FULL_ATTENTION_LAYER_OP,
            "metal_residual",
            shape.clone(),
        ),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            let output = run_full_attention_residual(
                &runtime,
                &input_tensor,
                &weights,
                &attention_config,
                options.seq_len(),
            )?;
            std::hint::black_box(output);
            Ok(())
        },
    )?;
    let block = run_benchmark(
        BenchCase::new(QWEN_FULL_ATTENTION_BLOCK_OP, "metal_fused", shape),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            let output = run_full_attention_block(
                &runtime,
                &input_tensor,
                &weights,
                &attention_config,
                options.seq_len(),
            )?;
            std::hint::black_box(output);
            Ok(())
        },
    )?;

    Ok(vec![
        LayerBenchResultRecord::from_runtime_result(
            METAL_BACKEND_ID,
            options.layer(),
            options.seq_len(),
            attention_config.hidden_size,
            &residual,
        )
        .with_output_checksum(residual_checksum.0, residual_checksum.1),
        LayerBenchResultRecord::from_runtime_result(
            METAL_BACKEND_ID,
            options.layer(),
            options.seq_len(),
            attention_config.hidden_size,
            &block,
        )
        .with_output_checksum(block_checksum.0, block_checksum.1),
    ])
}

struct FullLayerBenchWeights<'rt> {
    q_proj: MetalQ4AffineMatrix<'rt>,
    k_proj: MetalQ4AffineMatrix<'rt>,
    v_proj: MetalQ4AffineMatrix<'rt>,
    o_proj: MetalQ4AffineMatrix<'rt>,
    mlp_gate_proj: MetalQ4AffineMatrix<'rt>,
    mlp_up_proj: MetalQ4AffineMatrix<'rt>,
    mlp_down_proj: MetalQ4AffineMatrix<'rt>,
    input_layernorm_weight: Tensor<'rt>,
    post_attention_layernorm_weight: Tensor<'rt>,
    q_norm_weight: Tensor<'rt>,
    k_norm_weight: Tensor<'rt>,
}

impl<'rt> FullLayerBenchWeights<'rt> {
    fn upload(
        runtime: &'rt MetalRuntime,
        q4: &QwenMlxFullAttentionLayerQ4Weights,
        dense: &QwenMlxFullAttentionLayerDenseWeights,
        config: &QwenFullAttentionConfig,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: runtime.upload_q4_affine(&q4.q_proj.matrix)?,
            k_proj: runtime.upload_q4_affine(&q4.k_proj.matrix)?,
            v_proj: runtime.upload_q4_affine(&q4.v_proj.matrix)?,
            o_proj: runtime.upload_q4_affine(&q4.o_proj.matrix)?,
            mlp_gate_proj: runtime.upload_q4_affine(&q4.mlp.gate_proj.matrix)?,
            mlp_up_proj: runtime.upload_q4_affine(&q4.mlp.up_proj.matrix)?,
            mlp_down_proj: runtime.upload_q4_affine(&q4.mlp.down_proj.matrix)?,
            input_layernorm_weight: runtime.tensor_from_f32_slice(
                [config.hidden_size],
                &dense.input_layernorm_weight.values,
            )?,
            post_attention_layernorm_weight: runtime.tensor_from_f32_slice(
                [config.hidden_size],
                &dense.post_attention_layernorm_weight.values,
            )?,
            q_norm_weight: runtime
                .tensor_from_f32_slice([config.head_dim], &dense.q_norm_weight.values)?,
            k_norm_weight: runtime
                .tensor_from_f32_slice([config.head_dim], &dense.k_norm_weight.values)?,
        })
    }
}

fn run_full_attention_residual<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    weights: &FullLayerBenchWeights<'rt>,
    config: &QwenFullAttentionConfig,
    seq_len: usize,
) -> Result<Tensor<'rt>> {
    let attention_input = runtime.rms_norm_f32(
        input,
        &weights.input_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let q_and_gate = runtime.linear_q4_fused(&attention_input, &weights.q_proj, None)?;
    let (q_raw, q_gate) =
        runtime.split_q_gate_f32(&q_and_gate, config.num_attention_heads, config.head_dim)?;
    let q = runtime.rms_norm_f32(&q_raw, &weights.q_norm_weight, config.rms_norm_epsilon)?;
    let k = runtime
        .linear_q4_fused(&attention_input, &weights.k_proj, None)?
        .reshape([seq_len * config.num_key_value_heads, config.head_dim])?;
    let k = runtime.rms_norm_f32(&k, &weights.k_norm_weight, config.rms_norm_epsilon)?;
    let v = runtime
        .linear_q4_fused(&attention_input, &weights.v_proj, None)?
        .reshape([seq_len * config.num_key_value_heads, config.head_dim])?;
    let q_rope = runtime.rope_f32(
        &q,
        seq_len,
        config.num_attention_heads,
        config.head_dim,
        config.rotary_dim,
        config.rope_theta,
    )?;
    let k_rope = runtime.rope_f32(
        &k,
        seq_len,
        config.num_key_value_heads,
        config.head_dim,
        config.rotary_dim,
        config.rope_theta,
    )?;
    let context = runtime.causal_attention_f32(
        &q_rope,
        &k_rope,
        &v,
        CausalAttentionF32Dispatch {
            seq_len,
            num_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
        },
    )?;
    let gated_context = runtime.sigmoid_mul_f32(&q_gate, &context)?;
    let gated_context =
        gated_context.reshape([seq_len, config.num_attention_heads * config.head_dim])?;
    let attention = runtime.linear_q4_fused(&gated_context, &weights.o_proj, None)?;
    runtime.add_f32(input, &attention)
}

fn run_full_attention_block<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    weights: &FullLayerBenchWeights<'rt>,
    config: &QwenFullAttentionConfig,
    seq_len: usize,
) -> Result<Tensor<'rt>> {
    let attention_residual = run_full_attention_residual(runtime, input, weights, config, seq_len)?;
    let mlp_input = runtime.rms_norm_f32(
        &attention_residual,
        &weights.post_attention_layernorm_weight,
        config.rms_norm_epsilon,
    )?;
    let mlp_output = runtime.mlp_q4_fused(
        &mlp_input,
        &weights.mlp_gate_proj,
        &weights.mlp_up_proj,
        &weights.mlp_down_proj,
    )?;
    runtime.add_f32(&attention_residual, &mlp_output)
}

fn read_qwen_config(snapshot_dir: &Path) -> Result<QwenMlxConfig> {
    let config_path = snapshot_dir.join("config.json");
    let config_json = fs::read_to_string(&config_path).map_err(|error| {
        RuntimeError::new(format!(
            "failed to read config from {}: {error}",
            config_path.display()
        ))
    })?;
    QwenMlxConfig::from_json_str(&config_json)
}

fn resolve_model_snapshot_dir(model_dir: &Path) -> Result<PathBuf> {
    if model_dir.join("config.json").exists()
        && model_dir.join("model.safetensors.index.json").exists()
    {
        return Ok(model_dir.to_path_buf());
    }

    let main_ref = model_dir.join("refs/main");
    if main_ref.exists() {
        let revision = fs::read_to_string(&main_ref).map_err(|error| {
            RuntimeError::new(format!("failed to read {}: {error}", main_ref.display()))
        })?;
        let snapshot = model_dir.join("snapshots").join(revision.trim());
        if snapshot.join("config.json").exists()
            && snapshot.join("model.safetensors.index.json").exists()
        {
            return Ok(snapshot);
        }
    }

    Err(RuntimeError::new(format!(
        "model dir {} must be a snapshot with config.json/model.safetensors.index.json or a Hugging Face cache repo with refs/main",
        model_dir.display()
    ))
    .into())
}

fn validate_full_attention_layer_kind(config: &QwenMlxConfig, layer: usize) -> Result<()> {
    let Some(layer_type) = config.text_config.layer_types.get(layer) else {
        return Err(RuntimeError::new(format!(
            "layer {layer} is outside layer_types length {}",
            config.text_config.layer_types.len()
        ))
        .into());
    };
    if layer_type != "full_attention" {
        return Err(RuntimeError::new(format!(
            "layer {layer} has type {layer_type}, expected full_attention"
        ))
        .into());
    }
    Ok(())
}

fn deterministic_input(seq_len: usize, hidden_size: usize) -> Result<Vec<f32>> {
    let element_count = seq_len
        .checked_mul(hidden_size)
        .ok_or_else(|| RuntimeError::new("deterministic input element count overflow"))?;
    Ok((0..element_count)
        .map(|index| {
            let centered = (index % 97) as f32 - 48.0;
            centered / 48.0
        })
        .collect())
}

fn layer_shape(layer: usize, seq_len: usize, hidden_size: usize) -> String {
    format!("layer={layer} seq_len={seq_len} hidden={hidden_size}")
}

fn checksum(values: &[f32]) -> (f64, f64) {
    values
        .iter()
        .fold((0.0_f64, 0.0_f64), |(sum, abs_sum), value| {
            let value = f64::from(*value);
            (sum + value, abs_sum + value.abs())
        })
}
