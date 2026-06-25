use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use ironspark_bench::{
    checkpoint_layer_bench_usage, BenchOutputFormat, CheckpointLayerBenchOptions,
    CheckpointLayerBenchSuite, LayerBenchResultRecord, METAL_BACKEND_ID,
    QWEN_FULL_ATTENTION_BLOCK_OP, QWEN_FULL_ATTENTION_LAYER_OP,
};
use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::forward::QwenFullAttentionConfig;
use ironspark_qwen::loader::{
    load_qwen_mlx_full_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_full_attention_layer_q4_from_shards, QwenMlxFullAttentionLayerDenseWeights,
    QwenMlxFullAttentionLayerQ4Weights, SafeTensorsShardSet,
};
use ironspark_runtime::backend::metal::{
    CausalAttentionF32Dispatch, FullAttentionQ4F32BlockWeights, FullAttentionQ4F32CoreWeights,
    FullAttentionQ4F32Dispatch, FullAttentionQ4F32Scratch, MetalQ4AffineMatrix,
    MetalQ4F16ConcatMatrix, MetalRuntime, RmsNormF32Input,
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

    let mut records = Vec::new();
    if matches!(
        options.suite(),
        CheckpointLayerBenchSuite::Layer | CheckpointLayerBenchSuite::All
    ) {
        records.extend(run_layer_benchmarks(
            &runtime,
            &input_tensor,
            &weights,
            &attention_config,
            options,
            &shape,
        )?);
    }
    if matches!(
        options.suite(),
        CheckpointLayerBenchSuite::PrefillOps | CheckpointLayerBenchSuite::All
    ) {
        let state = FullPrefillBenchState::prepare(
            &runtime,
            &input_tensor,
            &weights,
            &attention_config,
            options.seq_len(),
        )?;
        records.extend(run_prefill_op_benchmarks(
            &runtime,
            &input_tensor,
            &state,
            &weights,
            &attention_config,
            options,
            &shape,
        )?);
    }
    Ok(records)
}

struct FullLayerBenchWeights<'rt> {
    q_proj: MetalQ4AffineMatrix<'rt>,
    k_proj: MetalQ4AffineMatrix<'rt>,
    v_proj: MetalQ4AffineMatrix<'rt>,
    qkv_proj: MetalQ4F16ConcatMatrix<'rt>,
    o_proj: MetalQ4AffineMatrix<'rt>,
    mlp_gate_proj: MetalQ4AffineMatrix<'rt>,
    mlp_up_proj: MetalQ4AffineMatrix<'rt>,
    mlp_gate_up_proj: MetalQ4F16ConcatMatrix<'rt>,
    mlp_down_proj: MetalQ4AffineMatrix<'rt>,
    input_layernorm_weight: Tensor<'rt>,
    post_attention_layernorm_weight: Tensor<'rt>,
    q_norm_weight: Tensor<'rt>,
    k_norm_weight: Tensor<'rt>,
}

struct FullPrefillBenchState<'rt> {
    attention_input: Tensor<'rt>,
    q_and_gate: Tensor<'rt>,
    q_raw: Tensor<'rt>,
    q_gate: Tensor<'rt>,
    q: Tensor<'rt>,
    k_raw: Tensor<'rt>,
    k: Tensor<'rt>,
    v: Tensor<'rt>,
    q_rope: Tensor<'rt>,
    k_rope: Tensor<'rt>,
    context: Tensor<'rt>,
    gated_context: Tensor<'rt>,
    attention: Tensor<'rt>,
    attention_residual: Tensor<'rt>,
    mlp_input: Tensor<'rt>,
    mlp_gate: Tensor<'rt>,
    mlp_up: Tensor<'rt>,
    mlp_activated: Tensor<'rt>,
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
            qkv_proj: runtime.upload_q4_f16_concat(&[
                &q4.q_proj.matrix,
                &q4.k_proj.matrix,
                &q4.v_proj.matrix,
            ])?,
            o_proj: runtime.upload_q4_affine(&q4.o_proj.matrix)?,
            mlp_gate_proj: runtime.upload_q4_affine(&q4.mlp.gate_proj.matrix)?,
            mlp_up_proj: runtime.upload_q4_affine(&q4.mlp.up_proj.matrix)?,
            mlp_gate_up_proj: runtime
                .upload_q4_f16_concat(&[&q4.mlp.gate_proj.matrix, &q4.mlp.up_proj.matrix])?,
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

    fn core_weights(&self) -> FullAttentionQ4F32CoreWeights<'_, 'rt> {
        FullAttentionQ4F32CoreWeights {
            q_proj: &self.q_proj,
            k_proj: &self.k_proj,
            v_proj: &self.v_proj,
            qkv_proj: Some(&self.qkv_proj),
            o_proj: &self.o_proj,
            input_layernorm_weight: &self.input_layernorm_weight,
            q_norm_weight: &self.q_norm_weight,
            k_norm_weight: &self.k_norm_weight,
        }
    }

    fn block_weights(&self) -> FullAttentionQ4F32BlockWeights<'_, 'rt> {
        FullAttentionQ4F32BlockWeights {
            core: self.core_weights(),
            post_attention_layernorm_weight: &self.post_attention_layernorm_weight,
            mlp_gate_proj: &self.mlp_gate_proj,
            mlp_up_proj: &self.mlp_up_proj,
            mlp_gate_up_proj: Some(&self.mlp_gate_up_proj),
            mlp_down_proj: &self.mlp_down_proj,
        }
    }
}

impl<'rt> FullPrefillBenchState<'rt> {
    fn prepare(
        runtime: &'rt MetalRuntime,
        input: &Tensor<'rt>,
        weights: &FullLayerBenchWeights<'rt>,
        config: &QwenFullAttentionConfig,
        seq_len: usize,
    ) -> Result<Self> {
        let attention_input = runtime.rms_norm_f32(
            input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        let mut projections = runtime.linear_q4_fused_batch(
            &attention_input,
            &[&weights.q_proj, &weights.k_proj, &weights.v_proj],
        )?;
        let v = pop_projection(&mut projections, "v_proj")?
            .reshape([seq_len * config.num_key_value_heads, config.head_dim])?;
        let k_raw = pop_projection(&mut projections, "k_proj")?
            .reshape([seq_len * config.num_key_value_heads, config.head_dim])?;
        let q_and_gate = pop_projection(&mut projections, "q_proj")?;
        let (q_raw, q_gate) =
            runtime.split_q_gate_f32(&q_and_gate, config.num_attention_heads, config.head_dim)?;
        let mut normalized = runtime.rms_norm_f32_batch(&[
            RmsNormF32Input {
                input: &q_raw,
                weight: &weights.q_norm_weight,
                epsilon: config.rms_norm_epsilon,
            },
            RmsNormF32Input {
                input: &k_raw,
                weight: &weights.k_norm_weight,
                epsilon: config.rms_norm_epsilon,
            },
        ])?;
        let k = pop_projection(&mut normalized, "k_norm")?;
        let q = pop_projection(&mut normalized, "q_norm")?;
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
        let gated_context_heads = runtime.sigmoid_mul_f32(&q_gate, &context)?;
        let gated_context =
            gated_context_heads.reshape([seq_len, config.num_attention_heads * config.head_dim])?;
        let attention = runtime.linear_q4_fused(&gated_context, &weights.o_proj, None)?;
        let attention_residual = runtime.add_f32(input, &attention)?;
        let mlp_input = runtime.rms_norm_f32(
            &attention_residual,
            &weights.post_attention_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        let mlp_gate = runtime.linear_q4_fused(&mlp_input, &weights.mlp_gate_proj, None)?;
        let mlp_up = runtime.linear_q4_fused(&mlp_input, &weights.mlp_up_proj, None)?;
        let mlp_activated = runtime.silu_mul_f32(&mlp_gate, &mlp_up)?;

        Ok(Self {
            attention_input,
            q_and_gate,
            q_raw,
            q_gate,
            q,
            k_raw,
            k,
            v,
            q_rope,
            k_rope,
            context,
            gated_context,
            attention,
            attention_residual,
            mlp_input,
            mlp_gate,
            mlp_up,
            mlp_activated,
        })
    }
}

fn run_layer_benchmarks<'rt>(
    runtime: &'rt MetalRuntime,
    input_tensor: &Tensor<'rt>,
    weights: &FullLayerBenchWeights<'rt>,
    config: &QwenFullAttentionConfig,
    options: &CheckpointLayerBenchOptions,
    shape: &str,
) -> Result<Vec<LayerBenchResultRecord>> {
    let dispatch = full_attention_dispatch(config);
    let scratch =
        runtime.full_attention_q4_scratch(input_tensor, weights.block_weights(), dispatch)?;
    let residual_checksum = checksum(
        &run_full_attention_residual_scratch(
            runtime,
            input_tensor,
            weights,
            config,
            dispatch,
            &scratch,
        )?
        .read_f32()?,
    );
    let block_checksum = checksum(
        &run_full_attention_block_scratch(
            runtime,
            input_tensor,
            weights,
            config,
            dispatch,
            &scratch,
        )?
        .read_f32()?,
    );

    let residual = run_benchmark(
        BenchCase::new(QWEN_FULL_ATTENTION_LAYER_OP, "metal_residual", shape),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            let output = run_full_attention_residual_scratch(
                runtime,
                input_tensor,
                weights,
                config,
                dispatch,
                &scratch,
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
            let output = run_full_attention_block_scratch(
                runtime,
                input_tensor,
                weights,
                config,
                dispatch,
                &scratch,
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
            config.hidden_size,
            &residual,
        )
        .with_output_checksum(residual_checksum.0, residual_checksum.1),
        LayerBenchResultRecord::from_runtime_result(
            METAL_BACKEND_ID,
            options.layer(),
            options.seq_len(),
            config.hidden_size,
            &block,
        )
        .with_output_checksum(block_checksum.0, block_checksum.1),
    ])
}

fn run_prefill_op_benchmarks<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    state: &FullPrefillBenchState<'rt>,
    weights: &FullLayerBenchWeights<'rt>,
    config: &QwenFullAttentionConfig,
    options: &CheckpointLayerBenchOptions,
    shape: &str,
) -> Result<Vec<LayerBenchResultRecord>> {
    let seq_len = options.seq_len();
    let mut records = Vec::new();
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "input_norm",
        || {
            Ok(vec![runtime.rms_norm_f32(
                input,
                &weights.input_layernorm_weight,
                config.rms_norm_epsilon,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "q_proj",
        || {
            Ok(vec![runtime.linear_q4_fused(
                &state.attention_input,
                &weights.q_proj,
                None,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "k_proj",
        || {
            Ok(vec![runtime.linear_q4_fused(
                &state.attention_input,
                &weights.k_proj,
                None,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "v_proj",
        || {
            Ok(vec![runtime.linear_q4_fused(
                &state.attention_input,
                &weights.v_proj,
                None,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "qkv_batch",
        || {
            runtime.linear_q4_fused_batch(
                &state.attention_input,
                &[&weights.q_proj, &weights.k_proj, &weights.v_proj],
            )
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "split_q_gate",
        || {
            let (q, gate) = runtime.split_q_gate_f32(
                &state.q_and_gate,
                config.num_attention_heads,
                config.head_dim,
            )?;
            Ok(vec![q, gate])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "qk_norm",
        || {
            Ok(vec![
                runtime.rms_norm_f32(
                    &state.q_raw,
                    &weights.q_norm_weight,
                    config.rms_norm_epsilon,
                )?,
                runtime.rms_norm_f32(
                    &state.k_raw,
                    &weights.k_norm_weight,
                    config.rms_norm_epsilon,
                )?,
            ])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "qk_norm_batch",
        || {
            runtime.rms_norm_f32_batch(&[
                RmsNormF32Input {
                    input: &state.q_raw,
                    weight: &weights.q_norm_weight,
                    epsilon: config.rms_norm_epsilon,
                },
                RmsNormF32Input {
                    input: &state.k_raw,
                    weight: &weights.k_norm_weight,
                    epsilon: config.rms_norm_epsilon,
                },
            ])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "q_rope",
        || {
            Ok(vec![runtime.rope_f32(
                &state.q,
                seq_len,
                config.num_attention_heads,
                config.head_dim,
                config.rotary_dim,
                config.rope_theta,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "k_rope",
        || {
            Ok(vec![runtime.rope_f32(
                &state.k,
                seq_len,
                config.num_key_value_heads,
                config.head_dim,
                config.rotary_dim,
                config.rope_theta,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "causal_attention",
        || {
            Ok(vec![runtime.causal_attention_f32(
                &state.q_rope,
                &state.k_rope,
                &state.v,
                CausalAttentionF32Dispatch {
                    seq_len,
                    num_heads: config.num_attention_heads,
                    num_kv_heads: config.num_key_value_heads,
                    head_dim: config.head_dim,
                },
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "q_gate",
        || Ok(vec![runtime.sigmoid_mul_f32(&state.q_gate, &state.context)?]),
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "o_proj",
        || {
            Ok(vec![runtime.linear_q4_fused(
                &state.gated_context,
                &weights.o_proj,
                None,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "attention_residual_add",
        || Ok(vec![runtime.add_f32(input, &state.attention)?]),
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "post_attention_norm",
        || {
            Ok(vec![runtime.rms_norm_f32(
                &state.attention_residual,
                &weights.post_attention_layernorm_weight,
                config.rms_norm_epsilon,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "mlp_gate_proj",
        || {
            Ok(vec![runtime.linear_q4_fused(
                &state.mlp_input,
                &weights.mlp_gate_proj,
                None,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "mlp_up_proj",
        || {
            Ok(vec![runtime.linear_q4_fused(
                &state.mlp_input,
                &weights.mlp_up_proj,
                None,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "mlp_silu_mul",
        || Ok(vec![runtime.silu_mul_f32(&state.mlp_gate, &state.mlp_up)?]),
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "mlp_down_proj",
        || {
            Ok(vec![runtime.linear_q4_fused(
                &state.mlp_activated,
                &weights.mlp_down_proj,
                None,
            )?])
        },
    )?);
    records.push(run_prefill_op_bench(
        options,
        config,
        shape,
        "mlp_fused",
        || {
            Ok(vec![runtime.mlp_q4_fused(
                &state.mlp_input,
                &weights.mlp_gate_proj,
                &weights.mlp_up_proj,
                &weights.mlp_down_proj,
            )?])
        },
    )?);
    Ok(records)
}

fn run_prefill_op_bench<'rt>(
    options: &CheckpointLayerBenchOptions,
    config: &QwenFullAttentionConfig,
    shape: &str,
    name: &str,
    mut op: impl FnMut() -> Result<Vec<Tensor<'rt>>>,
) -> Result<LayerBenchResultRecord> {
    let output_checksum = checksum_tensors(&op()?)?;
    let result = run_benchmark(
        BenchCase::new(full_attention_op_name(name), "metal_prefill_op", shape),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            let output = op()?;
            std::hint::black_box(output);
            Ok(())
        },
    )?;
    Ok(LayerBenchResultRecord::from_runtime_result(
        METAL_BACKEND_ID,
        options.layer(),
        options.seq_len(),
        config.hidden_size,
        &result,
    )
    .with_output_checksum(output_checksum.0, output_checksum.1))
}

fn run_full_attention_residual_scratch<'scratch, 'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    weights: &FullLayerBenchWeights<'rt>,
    _config: &QwenFullAttentionConfig,
    dispatch: FullAttentionQ4F32Dispatch,
    scratch: &'scratch FullAttentionQ4F32Scratch<'rt>,
) -> Result<&'scratch Tensor<'rt>> {
    runtime.full_attention_q4_residual_fused_with_scratch(
        input,
        weights.core_weights(),
        dispatch,
        scratch,
    )
}

fn run_full_attention_block_scratch<'scratch, 'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    weights: &FullLayerBenchWeights<'rt>,
    _config: &QwenFullAttentionConfig,
    dispatch: FullAttentionQ4F32Dispatch,
    scratch: &'scratch FullAttentionQ4F32Scratch<'rt>,
) -> Result<&'scratch Tensor<'rt>> {
    runtime.full_attention_q4_block_fused_with_scratch(
        input,
        weights.block_weights(),
        dispatch,
        scratch,
    )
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

fn pop_projection<'rt>(outputs: &mut Vec<Tensor<'rt>>, name: &str) -> Result<Tensor<'rt>> {
    outputs
        .pop()
        .ok_or_else(|| RuntimeError::new(format!("missing {name} output")).into())
}

fn full_attention_dispatch(config: &QwenFullAttentionConfig) -> FullAttentionQ4F32Dispatch {
    FullAttentionQ4F32Dispatch {
        num_attention_heads: config.num_attention_heads,
        num_key_value_heads: config.num_key_value_heads,
        head_dim: config.head_dim,
        rotary_dim: config.rotary_dim,
        rope_theta: config.rope_theta,
        rms_norm_epsilon: config.rms_norm_epsilon,
    }
}

fn full_attention_op_name(name: &str) -> String {
    format!("qwen_full_attention_{name}")
}

fn checksum_tensors(tensors: &[Tensor<'_>]) -> Result<(f64, f64)> {
    let mut total = (0.0_f64, 0.0_f64);
    for tensor in tensors {
        let tensor_checksum = checksum(&tensor.read_f32()?);
        total.0 += tensor_checksum.0;
        total.1 += tensor_checksum.1;
    }
    Ok(total)
}

fn checksum(values: &[f32]) -> (f64, f64) {
    values
        .iter()
        .fold((0.0_f64, 0.0_f64), |(sum, abs_sum), value| {
            let value = f64::from(*value);
            (sum + value, abs_sum + value.abs())
        })
}
