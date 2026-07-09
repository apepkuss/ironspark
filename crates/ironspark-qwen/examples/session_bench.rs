use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::forward::{QwenFullAttentionConfig, QwenLinearAttentionConfig};
use ironspark_qwen::generation::{
    qwen_mlx_embed_tokens_metal_fused, qwen_mlx_model_hidden_metal_fused,
    qwen_mlx_prefill_last_logits_metal_fused, qwen_mlx_prefill_logits_metal_fused,
    QwenMlxMetalSession,
};
use ironspark_qwen::loader::{
    load_mlx_dense_tensor_by_name_from_shards, load_mlx_q4_affine_tensor_by_name_from_shards,
    load_qwen_mlx_full_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_full_attention_layer_q4_from_shards,
    load_qwen_mlx_linear_attention_layer_dense_weights_from_shards,
    load_qwen_mlx_linear_attention_layer_q4_from_shards, SafeTensorDType, SafeTensorsShardSet,
};
use ironspark_qwen::model::{
    QwenMlxFullAttentionLayerWeights, QwenMlxLayerWeights, QwenMlxLinearAttentionLayerWeights,
    QwenMlxModelWeights,
};
use ironspark_qwen::session_bench::{BenchSuite, LayerMode, OutputMode, SessionBenchOptions};
use ironspark_runtime::backend::metal::{
    CausalAttentionF32Dispatch, GatedDeltaF32Dispatch, GatedDeltaF32Inputs,
    GatedDeltaStepF32Dispatch, GatedDeltaStepF32Inputs, GatedDeltaWithStateF32Inputs,
    MetalF32KvCache, MetalQ4AffineMatrix, MetalRuntime, RmsNormF32Input, RopeF32Dispatch,
};
use ironspark_runtime::bench::{run_benchmark, BenchCase, BenchResult, WorkloadEstimate};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::tensor::Tensor;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", SessionBenchOptions::usage());
        return Ok(());
    }
    let options = SessionBenchOptions::parse(args)?;
    let snapshot = find_snapshot_dir(&options)?;
    let config_json = fs::read_to_string(snapshot.join("config.json")).map_err(|error| {
        RuntimeError::new(format!(
            "failed to read config from {}: {error}",
            snapshot.display()
        ))
    })?;
    let config = QwenMlxConfig::from_json_str(&config_json)?;
    let shards =
        SafeTensorsShardSet::from_index_file(snapshot.join("model.safetensors.index.json"))?;
    let model = load_partial_model(&shards, config, &options)?;
    let runtime = MetalRuntime::new()?;
    let prefix = token_ids(options.seq_len(), 1);
    let decode_tokens = token_ids(options.decode_len(), 101);

    println!(
        "session_bench model={} {} warmup={} iters={}",
        snapshot.display(),
        options.shape(),
        options.warmup_iters(),
        options.measure_iters()
    );

    match options.bench_suite() {
        BenchSuite::Session => {
            run_session_benchmarks(&runtime, &model, &prefix, &decode_tokens, &options)?
        }
        BenchSuite::LinearPrefillOps => {
            run_linear_prefill_ops_benchmarks(&runtime, &model, &prefix, &options)?
        }
        BenchSuite::LinearDecodeOps => {
            run_linear_decode_ops_benchmarks(&runtime, &model, &prefix, decode_tokens[0], &options)?
        }
        BenchSuite::FullPrefillOps => {
            run_full_prefill_ops_benchmarks(&runtime, &model, &prefix, &options)?
        }
        BenchSuite::FullPrefillProfile => {
            run_full_prefill_profile_benchmarks(&runtime, &model, &prefix, &options)?
        }
        BenchSuite::FullDecodeOps => {
            run_full_decode_ops_benchmarks(&runtime, &model, &prefix, decode_tokens[0], &options)?
        }
    }

    Ok(())
}

fn run_session_benchmarks(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    decode_tokens: &[u32],
    options: &SessionBenchOptions,
) -> Result<()> {
    println!(
        "{}",
        bench_stateless_prefill(runtime, model, prefix, options)?.to_line()
    );
    println!(
        "{}",
        bench_session_batched_prefill(runtime, model, prefix, options)?.to_line()
    );
    println!(
        "{}",
        bench_session_decode(runtime, model, prefix, decode_tokens[0], options)?.to_line()
    );
    println!(
        "{}",
        bench_session_prefill_decode(runtime, model, prefix, decode_tokens, options)?.to_line()
    );
    Ok(())
}

fn run_full_prefill_profile_benchmarks(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    options: &SessionBenchOptions,
) -> Result<()> {
    for _ in 0..options.warmup_iters() {
        let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
        let profile = session.profile_first_full_attention_prefill(prefix)?;
        std::hint::black_box(profile);
    }

    for iter in 0..options.measure_iters() {
        let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
        let started = Instant::now();
        let profile = session.profile_first_full_attention_prefill(prefix)?;
        let wall = started.elapsed();
        let stage_total = profile
            .steps
            .iter()
            .map(|step| step.elapsed)
            .sum::<std::time::Duration>();
        println!(
            "full_prefill_profile iter={iter} layer={} seq_len={} wall_us={:.3} stage_total_us={:.3}",
            profile.layer_index,
            profile.seq_len,
            wall.as_secs_f64() * 1_000_000.0,
            stage_total.as_secs_f64() * 1_000_000.0
        );
        for step in &profile.steps {
            println!(
                "full_prefill_profile_step iter={iter} layer={} seq_len={} step={} elapsed_us={:.3}",
                profile.layer_index,
                profile.seq_len,
                step.name,
                step.elapsed.as_secs_f64() * 1_000_000.0
            );
        }
    }
    Ok(())
}

fn bench_stateless_prefill(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    options: &SessionBenchOptions,
) -> Result<BenchResult> {
    run_benchmark(
        BenchCase::new("qwen_session", "stateless_prefill", options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            let output = run_stateless_prefill(runtime, model, prefix, options)?;
            std::hint::black_box(output);
            Ok(())
        },
    )
}

fn bench_session_batched_prefill(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    options: &SessionBenchOptions,
) -> Result<BenchResult> {
    let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
    run_benchmark(
        BenchCase::new("qwen_session", "session_batched_prefill", options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            let output = run_session_prefill(&mut session, prefix, options)?;
            std::hint::black_box(output);
            Ok(())
        },
    )
}

fn bench_session_decode(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    decode_token: u32,
    options: &SessionBenchOptions,
) -> Result<BenchResult> {
    let mut samples = Vec::with_capacity(options.measure_iters());
    for _ in 0..options.warmup_iters() {
        let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
        run_session_prefill(&mut session, prefix, options)?;
        let output = run_session_decode(&mut session, decode_token, options)?;
        std::hint::black_box(output);
    }
    for _ in 0..options.measure_iters() {
        let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
        run_session_prefill(&mut session, prefix, options)?;
        let started = Instant::now();
        let output = run_session_decode(&mut session, decode_token, options)?;
        samples.push(started.elapsed());
        std::hint::black_box(output);
    }
    BenchResult::from_samples(
        BenchCase::new("qwen_session", "session_decode", options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        &samples,
    )
}

fn bench_session_prefill_decode(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    decode_tokens: &[u32],
    options: &SessionBenchOptions,
) -> Result<BenchResult> {
    let mut session = QwenMlxMetalSession::new(runtime, model, options.max_seq_len())?;
    run_benchmark(
        BenchCase::new("qwen_session", "session_prefill_decode", options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        || {
            let prefill = run_session_prefill(&mut session, prefix, options)?;
            std::hint::black_box(prefill);
            for token in decode_tokens {
                let output = run_session_decode(&mut session, *token, options)?;
                std::hint::black_box(output);
            }
            Ok(())
        },
    )
}

fn run_stateless_prefill(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    options: &SessionBenchOptions,
) -> Result<Vec<f32>> {
    match options.output_mode() {
        OutputMode::Logits => qwen_mlx_prefill_logits_metal_fused(runtime, prefix, model),
        OutputMode::LastLogits => qwen_mlx_prefill_last_logits_metal_fused(runtime, prefix, model),
        OutputMode::Hidden => {
            let embeddings = qwen_mlx_embed_tokens_metal_fused(runtime, prefix, model)?;
            qwen_mlx_model_hidden_metal_fused(runtime, &embeddings, model)
        }
    }
}

fn run_session_prefill(
    session: &mut QwenMlxMetalSession<'_, '_>,
    prefix: &[u32],
    options: &SessionBenchOptions,
) -> Result<Vec<f32>> {
    match options.output_mode() {
        OutputMode::Logits => session.prefill_logits_batched(prefix),
        OutputMode::LastLogits => session.prefill_last_logits_batched(prefix),
        OutputMode::Hidden => session.prefill_hidden_batched(prefix),
    }
}

fn run_session_decode(
    session: &mut QwenMlxMetalSession<'_, '_>,
    token: u32,
    options: &SessionBenchOptions,
) -> Result<Vec<f32>> {
    match options.output_mode() {
        OutputMode::Logits | OutputMode::LastLogits => session.decode_logits(token),
        OutputMode::Hidden => session.decode_hidden(token),
    }
}

fn run_linear_prefill_ops_benchmarks(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    options: &SessionBenchOptions,
) -> Result<()> {
    let layer = first_linear_layer(model)?;
    let config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
    let weights = LinearPrefillBenchWeights::upload(runtime, layer, &config)?;
    let state = LinearPrefillBenchState::prepare(runtime, model, layer, &weights, &config, prefix)?;

    print_linear_prefill_op_bench(options, "input_norm", || {
        let output = runtime.rms_norm_f32(
            &state.input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "in_proj_qkv", || {
        let output = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_qkv, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "in_proj_z", || {
        let output = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_z, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "in_proj_a", || {
        let output = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_a, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "in_proj_b", || {
        let output = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_b, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "in_proj_all", || {
        let qkv = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_qkv, None)?;
        let z = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_z, None)?;
        let a = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_a, None)?;
        let b = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_b, None)?;
        std::hint::black_box((qkv, z, a, b));
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "in_proj_batch", || {
        let output = runtime.linear_q4_fused_batch(
            &state.attention_input,
            &[
                &weights.in_proj_qkv,
                &weights.in_proj_z,
                &weights.in_proj_a,
                &weights.in_proj_b,
            ],
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "qkv_conv", || {
        let output =
            runtime.depthwise_causal_conv1d_silu_f32(&state.qkv, &weights.conv1d_weight)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "split_qkv", || {
        let output = runtime.split_qkv_f32(
            &state.conv_out,
            config.num_key_heads,
            config.num_value_heads,
            config.key_head_dim,
            config.value_head_dim,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "qk_norm", || {
        let q = runtime.rms_norm_f32(&state.q_raw, &weights.q_norm_weight, 1.0e-6)?;
        let k = runtime.rms_norm_f32(&state.k_raw, &weights.k_norm_weight, 1.0e-6)?;
        std::hint::black_box((q, k));
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "qk_norm_batch", || {
        let output = runtime.rms_norm_f32_batch(&[
            RmsNormF32Input {
                input: &state.q_raw,
                weight: &weights.q_norm_weight,
                epsilon: 1.0e-6,
            },
            RmsNormF32Input {
                input: &state.k_raw,
                weight: &weights.k_norm_weight,
                epsilon: 1.0e-6,
            },
        ])?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "gated_delta", || {
        let output = runtime.gated_delta_f32(
            GatedDeltaF32Inputs {
                q: &state.q,
                k: &state.k,
                v: &state.v,
                a: &state.a,
                b: &state.b,
                a_log: &weights.a_log,
                dt_bias: &weights.dt_bias,
            },
            GatedDeltaF32Dispatch {
                seq_len: prefix.len(),
                num_key_heads: config.num_key_heads,
                num_value_heads: config.num_value_heads,
                key_head_dim: config.key_head_dim,
                value_head_dim: config.value_head_dim,
            },
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "gated_delta_with_state", || {
        let output = runtime.gated_delta_f32_with_state(
            GatedDeltaWithStateF32Inputs {
                q: &state.q,
                k: &state.k,
                v: &state.v,
                a: &state.a,
                b: &state.b,
                a_log: &weights.a_log,
                dt_bias: &weights.dt_bias,
                state: &state.recurrent_state,
            },
            GatedDeltaF32Dispatch {
                seq_len: prefix.len(),
                num_key_heads: config.num_key_heads,
                num_value_heads: config.num_value_heads,
                key_head_dim: config.key_head_dim,
                value_head_dim: config.value_head_dim,
            },
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "cache_history_copy", || {
        let history_capacity = config.conv_kernel_dim - 1;
        let history_len = prefix.len().min(history_capacity);
        if history_len > 0 {
            runtime.copy_f32(
                &state.qkv,
                &state.conv_history,
                (prefix.len() - history_len) * config.qkv_features,
                0,
                history_len * config.qkv_features,
            )?;
        }
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "cache_hydrate_host_legacy", || {
        let output = linear_prefill_hydrate_host(
            runtime,
            &state.qkv,
            &state.k,
            &state.v,
            &state.a,
            &state.b,
            layer,
            &config,
            prefix.len(),
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "linear_attn_norm", || {
        let output = runtime.rms_norm_f32(
            &state.y,
            &weights.linear_attn_norm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "z_gate", || {
        let output = runtime.silu_mul_f32(&state.z_heads, &state.normed)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "out_proj", || {
        let output = runtime.linear_q4_fused(&state.gated, &weights.out_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "attention_residual_add", || {
        let output = runtime.add_f32(&state.input, &state.attention)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "post_attention_norm", || {
        let output = runtime.rms_norm_f32(
            &state.attention_residual,
            &weights.post_attention_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "mlp_gate_proj", || {
        let output = runtime.linear_q4_fused(&state.mlp_input, &weights.mlp_gate_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "mlp_up_proj", || {
        let output = runtime.linear_q4_fused(&state.mlp_input, &weights.mlp_up_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "mlp_silu_mul", || {
        let output = runtime.silu_mul_f32(&state.mlp_gate, &state.mlp_up)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "mlp_down_proj", || {
        let output = runtime.linear_q4_fused(&state.mlp_activated, &weights.mlp_down_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "mlp_all", || {
        let gate = runtime.linear_q4_fused(&state.mlp_input, &weights.mlp_gate_proj, None)?;
        let up = runtime.linear_q4_fused(&state.mlp_input, &weights.mlp_up_proj, None)?;
        let activated = runtime.silu_mul_f32(&gate, &up)?;
        let output = runtime.linear_q4_fused(&activated, &weights.mlp_down_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_prefill_op_bench(options, "mlp_fused", || {
        let output = runtime.mlp_q4_fused(
            &state.mlp_input,
            &weights.mlp_gate_proj,
            &weights.mlp_up_proj,
            &weights.mlp_down_proj,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    Ok(())
}

fn run_linear_decode_ops_benchmarks(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    decode_token: u32,
    options: &SessionBenchOptions,
) -> Result<()> {
    let layer = first_linear_layer(model)?;
    let config = QwenLinearAttentionConfig::from_text_config(&model.config.text_config)?;
    let weights = LinearPrefillBenchWeights::upload(runtime, layer, &config)?;
    let state = LinearDecodeBenchState::prepare(
        runtime,
        model,
        layer,
        &weights,
        &config,
        prefix,
        decode_token,
    )?;

    print_linear_decode_op_bench(options, "input_norm", || {
        let output = runtime.rms_norm_f32(
            &state.input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "in_proj_all", || {
        let qkv = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_qkv, None)?;
        let z = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_z, None)?;
        let a = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_a, None)?;
        let b = runtime.linear_q4_fused(&state.attention_input, &weights.in_proj_b, None)?;
        std::hint::black_box((qkv, z, a, b));
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "in_proj_batch", || {
        let output = runtime.linear_q4_fused_batch(
            &state.attention_input,
            &[
                &weights.in_proj_qkv,
                &weights.in_proj_z,
                &weights.in_proj_a,
                &weights.in_proj_b,
            ],
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "decode_conv", || {
        let output = runtime.linear_attention_decode_conv1d_silu_f32(
            &state.qkv,
            &state.conv_history,
            &weights.conv1d_weight,
            state.history_len,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "split_qkv", || {
        let output = runtime.split_qkv_f32(
            &state.conv_out,
            config.num_key_heads,
            config.num_value_heads,
            config.key_head_dim,
            config.value_head_dim,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "qk_norm", || {
        let q = runtime.rms_norm_f32(&state.q_raw, &weights.q_norm_weight, 1.0e-6)?;
        let k = runtime.rms_norm_f32(&state.k_raw, &weights.k_norm_weight, 1.0e-6)?;
        std::hint::black_box((q, k));
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "qk_norm_batch", || {
        let output = runtime.rms_norm_f32_batch(&[
            RmsNormF32Input {
                input: &state.q_raw,
                weight: &weights.q_norm_weight,
                epsilon: 1.0e-6,
            },
            RmsNormF32Input {
                input: &state.k_raw,
                weight: &weights.k_norm_weight,
                epsilon: 1.0e-6,
            },
        ])?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "gated_delta_step", || {
        let output = runtime.gated_delta_step_f32(
            GatedDeltaStepF32Inputs {
                q: &state.q,
                k: &state.k,
                v: &state.v,
                a: &state.a,
                b: &state.b,
                a_log: &weights.a_log,
                dt_bias: &weights.dt_bias,
                state: &state.recurrent_state,
            },
            GatedDeltaStepF32Dispatch {
                num_key_heads: config.num_key_heads,
                num_value_heads: config.num_value_heads,
                key_head_dim: config.key_head_dim,
                value_head_dim: config.value_head_dim,
            },
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "linear_attn_norm", || {
        let output = runtime.rms_norm_f32(
            &state.y,
            &weights.linear_attn_norm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "z_gate", || {
        let output = runtime.silu_mul_f32(&state.z_heads, &state.normed)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "out_proj", || {
        let output = runtime.linear_q4_fused(&state.gated, &weights.out_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "attention_residual_add", || {
        let output = runtime.add_f32(&state.input, &state.attention)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "post_attention_norm", || {
        let output = runtime.rms_norm_f32(
            &state.attention_residual,
            &weights.post_attention_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "mlp_all", || {
        let gate = runtime.linear_q4_fused(&state.mlp_input, &weights.mlp_gate_proj, None)?;
        let up = runtime.linear_q4_fused(&state.mlp_input, &weights.mlp_up_proj, None)?;
        let activated = runtime.silu_mul_f32(&gate, &up)?;
        let output = runtime.linear_q4_fused(&activated, &weights.mlp_down_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_linear_decode_op_bench(options, "mlp_fused", || {
        let output = runtime.mlp_q4_fused(
            &state.mlp_input,
            &weights.mlp_gate_proj,
            &weights.mlp_up_proj,
            &weights.mlp_down_proj,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    Ok(())
}

fn run_full_prefill_ops_benchmarks(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    options: &SessionBenchOptions,
) -> Result<()> {
    let layer = first_full_layer(model)?;
    let config = QwenFullAttentionConfig::from_text_config(&model.config.text_config)?;
    let weights = FullAttentionBenchWeights::upload(runtime, layer, &config)?;
    let state = FullPrefillBenchState::prepare(runtime, model, &weights, &config, prefix)?;

    print_full_prefill_op_bench(options, "input_norm", || {
        let output = runtime.rms_norm_f32(
            &state.input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "q_proj", || {
        let output = runtime.linear_q4_fused(&state.attention_input, &weights.q_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "k_proj", || {
        let output = runtime.linear_q4_fused(&state.attention_input, &weights.k_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "v_proj", || {
        let output = runtime.linear_q4_fused(&state.attention_input, &weights.v_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "qkv_batch", || {
        let output = runtime.linear_q4_fused_batch(
            &state.attention_input,
            &[&weights.q_proj, &weights.k_proj, &weights.v_proj],
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "split_q_gate", || {
        let output = runtime.split_q_gate_f32(
            &state.q_and_gate,
            config.num_attention_heads,
            config.head_dim,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "qk_norm", || {
        let q = runtime.rms_norm_f32(
            &state.q_raw,
            &weights.q_norm_weight,
            config.rms_norm_epsilon,
        )?;
        let k = runtime.rms_norm_f32(
            &state.k_raw,
            &weights.k_norm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box((q, k));
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "qk_norm_batch", || {
        let output = runtime.rms_norm_f32_batch(&[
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
        ])?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "q_rope", || {
        let output = runtime.rope_f32(
            &state.q,
            prefix.len(),
            config.num_attention_heads,
            config.head_dim,
            config.rotary_dim,
            config.rope_theta,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "k_rope", || {
        let output = runtime.rope_f32(
            &state.k,
            prefix.len(),
            config.num_key_value_heads,
            config.head_dim,
            config.rotary_dim,
            config.rope_theta,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "causal_attention", || {
        let output = runtime.causal_attention_f32(
            &state.q_rope,
            &state.k_rope,
            &state.v,
            CausalAttentionF32Dispatch {
                seq_len: prefix.len(),
                num_heads: config.num_attention_heads,
                num_kv_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
            },
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "q_gate", || {
        let output = runtime.sigmoid_mul_f32(&state.q_gate, &state.context)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "o_proj", || {
        let output = runtime.linear_q4_fused(&state.gated_context, &weights.o_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "attention_residual_add", || {
        let output = runtime.add_f32(&state.input, &state.attention)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "post_attention_norm", || {
        let output = runtime.rms_norm_f32(
            &state.attention_residual,
            &weights.post_attention_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "mlp_gate_proj", || {
        let output = runtime.linear_q4_fused(&state.mlp_input, &weights.mlp_gate_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "mlp_up_proj", || {
        let output = runtime.linear_q4_fused(&state.mlp_input, &weights.mlp_up_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "mlp_silu_mul", || {
        let output = runtime.silu_mul_f32(&state.mlp_gate, &state.mlp_up)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "mlp_down_proj", || {
        let output = runtime.linear_q4_fused(&state.mlp_activated, &weights.mlp_down_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_prefill_op_bench(options, "mlp_fused", || {
        let output = runtime.mlp_q4_fused(
            &state.mlp_input,
            &weights.mlp_gate_proj,
            &weights.mlp_up_proj,
            &weights.mlp_down_proj,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    Ok(())
}

fn run_full_decode_ops_benchmarks(
    runtime: &MetalRuntime,
    model: &QwenMlxModelWeights,
    prefix: &[u32],
    decode_token: u32,
    options: &SessionBenchOptions,
) -> Result<()> {
    let layer = first_full_layer(model)?;
    let config = QwenFullAttentionConfig::from_text_config(&model.config.text_config)?;
    let weights = FullAttentionBenchWeights::upload(runtime, layer, &config)?;
    let state =
        FullDecodeBenchState::prepare(runtime, model, &weights, &config, prefix, decode_token)?;

    print_full_decode_op_bench(options, "input_norm", || {
        let output = runtime.rms_norm_f32(
            &state.input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "qkv_batch", || {
        let output = runtime.linear_q4_fused_batch(
            &state.attention_input,
            &[&weights.q_proj, &weights.k_proj, &weights.v_proj],
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "split_q_gate", || {
        let output = runtime.split_q_gate_f32(
            &state.q_and_gate,
            config.num_attention_heads,
            config.head_dim,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "qk_norm_batch", || {
        let output = runtime.rms_norm_f32_batch(&[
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
        ])?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "q_rope", || {
        let output = runtime.rope_f32_with_position_offset(
            &state.q,
            RopeF32Dispatch {
                seq_len: 1,
                num_heads: config.num_attention_heads,
                head_dim: config.head_dim,
                rotary_dim: config.rotary_dim,
                theta: config.rope_theta,
            },
            prefix.len(),
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "k_rope", || {
        let output = runtime.rope_f32_with_position_offset(
            &state.k,
            RopeF32Dispatch {
                seq_len: 1,
                num_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
                rotary_dim: config.rotary_dim,
                theta: config.rope_theta,
            },
            prefix.len(),
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "decode_attention_cached", || {
        let output = runtime.decode_attention_f32_cached(
            &state.q_rope,
            &state.cache,
            config.num_attention_heads,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "q_gate", || {
        let output = runtime.sigmoid_mul_f32(&state.q_gate, &state.context)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "o_proj", || {
        let output = runtime.linear_q4_fused(&state.gated_context, &weights.o_proj, None)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "attention_residual_add", || {
        let output = runtime.add_f32(&state.input, &state.attention)?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "post_attention_norm", || {
        let output = runtime.rms_norm_f32(
            &state.attention_residual,
            &weights.post_attention_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    print_full_decode_op_bench(options, "mlp_fused", || {
        let output = runtime.mlp_q4_fused(
            &state.mlp_input,
            &weights.mlp_gate_proj,
            &weights.mlp_up_proj,
            &weights.mlp_down_proj,
        )?;
        std::hint::black_box(output);
        Ok(())
    })?;
    Ok(())
}

fn print_linear_prefill_op_bench(
    options: &SessionBenchOptions,
    mode: &str,
    op: impl FnMut() -> Result<()>,
) -> Result<()> {
    let result = run_benchmark(
        BenchCase::new("qwen_linear_prefill", mode, options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        op,
    )?;
    println!("{}", result.to_line());
    Ok(())
}

fn print_linear_decode_op_bench(
    options: &SessionBenchOptions,
    mode: &str,
    op: impl FnMut() -> Result<()>,
) -> Result<()> {
    let result = run_benchmark(
        BenchCase::new("qwen_linear_decode", mode, options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        op,
    )?;
    println!("{}", result.to_line());
    Ok(())
}

fn print_full_prefill_op_bench(
    options: &SessionBenchOptions,
    mode: &str,
    op: impl FnMut() -> Result<()>,
) -> Result<()> {
    let result = run_benchmark(
        BenchCase::new("qwen_full_prefill", mode, options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        op,
    )?;
    println!("{}", result.to_line());
    Ok(())
}

fn print_full_decode_op_bench(
    options: &SessionBenchOptions,
    mode: &str,
    op: impl FnMut() -> Result<()>,
) -> Result<()> {
    let result = run_benchmark(
        BenchCase::new("qwen_full_decode", mode, options.shape()),
        options.bench_config(),
        WorkloadEstimate::new(),
        op,
    )?;
    println!("{}", result.to_line());
    Ok(())
}

struct FullAttentionBenchWeights<'rt> {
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

struct FullPrefillBenchState<'rt> {
    input: Tensor<'rt>,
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

struct FullDecodeBenchState<'rt> {
    input: Tensor<'rt>,
    attention_input: Tensor<'rt>,
    q_and_gate: Tensor<'rt>,
    q_raw: Tensor<'rt>,
    q_gate: Tensor<'rt>,
    q: Tensor<'rt>,
    k_raw: Tensor<'rt>,
    k: Tensor<'rt>,
    q_rope: Tensor<'rt>,
    cache: MetalF32KvCache<'rt>,
    context: Tensor<'rt>,
    gated_context: Tensor<'rt>,
    attention: Tensor<'rt>,
    attention_residual: Tensor<'rt>,
    mlp_input: Tensor<'rt>,
}

impl<'rt> FullAttentionBenchWeights<'rt> {
    fn upload(
        runtime: &'rt MetalRuntime,
        layer: &QwenMlxFullAttentionLayerWeights,
        config: &QwenFullAttentionConfig,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: runtime.upload_q4_affine(&layer.q4.q_proj.matrix)?,
            k_proj: runtime.upload_q4_affine(&layer.q4.k_proj.matrix)?,
            v_proj: runtime.upload_q4_affine(&layer.q4.v_proj.matrix)?,
            o_proj: runtime.upload_q4_affine(&layer.q4.o_proj.matrix)?,
            mlp_gate_proj: runtime.upload_q4_affine(&layer.q4.mlp.gate_proj.matrix)?,
            mlp_up_proj: runtime.upload_q4_affine(&layer.q4.mlp.up_proj.matrix)?,
            mlp_down_proj: runtime.upload_q4_affine(&layer.q4.mlp.down_proj.matrix)?,
            input_layernorm_weight: runtime.tensor_from_f32_slice(
                [config.hidden_size],
                &layer.dense.input_layernorm_weight.values,
            )?,
            post_attention_layernorm_weight: runtime.tensor_from_f32_slice(
                [config.hidden_size],
                &layer.dense.post_attention_layernorm_weight.values,
            )?,
            q_norm_weight: runtime
                .tensor_from_f32_slice([config.head_dim], &layer.dense.q_norm_weight.values)?,
            k_norm_weight: runtime
                .tensor_from_f32_slice([config.head_dim], &layer.dense.k_norm_weight.values)?,
        })
    }
}

impl<'rt> FullPrefillBenchState<'rt> {
    fn prepare(
        runtime: &'rt MetalRuntime,
        model: &QwenMlxModelWeights,
        weights: &FullAttentionBenchWeights<'rt>,
        config: &QwenFullAttentionConfig,
        prefix: &[u32],
    ) -> Result<Self> {
        let input_values = qwen_mlx_embed_tokens_metal_fused(runtime, prefix, model)?;
        let input =
            runtime.tensor_from_f32_slice([prefix.len(), config.hidden_size], &input_values)?;
        let attention_input = runtime.rms_norm_f32(
            &input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        let q_and_gate = runtime.linear_q4_fused(&attention_input, &weights.q_proj, None)?;
        let (q_raw, q_gate) =
            runtime.split_q_gate_f32(&q_and_gate, config.num_attention_heads, config.head_dim)?;
        let q = runtime.rms_norm_f32(&q_raw, &weights.q_norm_weight, config.rms_norm_epsilon)?;
        let k_raw = runtime
            .linear_q4_fused(&attention_input, &weights.k_proj, None)?
            .reshape([prefix.len() * config.num_key_value_heads, config.head_dim])?;
        let k = runtime.rms_norm_f32(&k_raw, &weights.k_norm_weight, config.rms_norm_epsilon)?;
        let v = runtime
            .linear_q4_fused(&attention_input, &weights.v_proj, None)?
            .reshape([prefix.len() * config.num_key_value_heads, config.head_dim])?;
        let q_rope = runtime.rope_f32(
            &q,
            prefix.len(),
            config.num_attention_heads,
            config.head_dim,
            config.rotary_dim,
            config.rope_theta,
        )?;
        let k_rope = runtime.rope_f32(
            &k,
            prefix.len(),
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
                seq_len: prefix.len(),
                num_heads: config.num_attention_heads,
                num_kv_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
            },
        )?;
        let gated_context_heads = runtime.sigmoid_mul_f32(&q_gate, &context)?;
        let gated_context = gated_context_heads
            .reshape([prefix.len(), config.num_attention_heads * config.head_dim])?;
        let attention = runtime.linear_q4_fused(&gated_context, &weights.o_proj, None)?;
        let attention_residual = runtime.add_f32(&input, &attention)?;
        let mlp_input = runtime.rms_norm_f32(
            &attention_residual,
            &weights.post_attention_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        let mlp_gate = runtime.linear_q4_fused(&mlp_input, &weights.mlp_gate_proj, None)?;
        let mlp_up = runtime.linear_q4_fused(&mlp_input, &weights.mlp_up_proj, None)?;
        let mlp_activated = runtime.silu_mul_f32(&mlp_gate, &mlp_up)?;

        Ok(Self {
            input,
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

impl<'rt> FullDecodeBenchState<'rt> {
    fn prepare(
        runtime: &'rt MetalRuntime,
        model: &QwenMlxModelWeights,
        weights: &FullAttentionBenchWeights<'rt>,
        config: &QwenFullAttentionConfig,
        prefix: &[u32],
        decode_token: u32,
    ) -> Result<Self> {
        let prefix_values = qwen_mlx_embed_tokens_metal_fused(runtime, prefix, model)?;
        let prefix_input =
            runtime.tensor_from_f32_slice([prefix.len(), config.hidden_size], &prefix_values)?;
        let prefix_attention_input = runtime.rms_norm_f32(
            &prefix_input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        let prefix_k_raw = runtime
            .linear_q4_fused(&prefix_attention_input, &weights.k_proj, None)?
            .reshape([prefix.len() * config.num_key_value_heads, config.head_dim])?;
        let prefix_k = runtime.rms_norm_f32(
            &prefix_k_raw,
            &weights.k_norm_weight,
            config.rms_norm_epsilon,
        )?;
        let prefix_k_rope = runtime.rope_f32(
            &prefix_k,
            prefix.len(),
            config.num_key_value_heads,
            config.head_dim,
            config.rotary_dim,
            config.rope_theta,
        )?;
        let prefix_v = runtime
            .linear_q4_fused(&prefix_attention_input, &weights.v_proj, None)?
            .reshape([prefix.len() * config.num_key_value_heads, config.head_dim])?;
        let mut cache = runtime.alloc_f32_kv_cache(
            prefix.len() + 1,
            config.num_key_value_heads,
            config.head_dim,
        )?;
        runtime.append_f32_kv_cache(&mut cache, &prefix_k_rope, &prefix_v)?;

        let input_values = qwen_mlx_embed_tokens_metal_fused(runtime, &[decode_token], model)?;
        let input = runtime.tensor_from_f32_slice([1, config.hidden_size], &input_values)?;
        let attention_input = runtime.rms_norm_f32(
            &input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        let q_and_gate = runtime.linear_q4_fused(&attention_input, &weights.q_proj, None)?;
        let (q_raw, q_gate) =
            runtime.split_q_gate_f32(&q_and_gate, config.num_attention_heads, config.head_dim)?;
        let q = runtime.rms_norm_f32(&q_raw, &weights.q_norm_weight, config.rms_norm_epsilon)?;
        let k_raw = runtime
            .linear_q4_fused(&attention_input, &weights.k_proj, None)?
            .reshape([config.num_key_value_heads, config.head_dim])?;
        let k = runtime.rms_norm_f32(&k_raw, &weights.k_norm_weight, config.rms_norm_epsilon)?;
        let v = runtime
            .linear_q4_fused(&attention_input, &weights.v_proj, None)?
            .reshape([config.num_key_value_heads, config.head_dim])?;
        let q_rope = runtime.rope_f32_with_position_offset(
            &q,
            RopeF32Dispatch {
                seq_len: 1,
                num_heads: config.num_attention_heads,
                head_dim: config.head_dim,
                rotary_dim: config.rotary_dim,
                theta: config.rope_theta,
            },
            prefix.len(),
        )?;
        let k_rope = runtime.rope_f32_with_position_offset(
            &k,
            RopeF32Dispatch {
                seq_len: 1,
                num_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
                rotary_dim: config.rotary_dim,
                theta: config.rope_theta,
            },
            prefix.len(),
        )?;
        runtime.append_f32_kv_cache(&mut cache, &k_rope, &v)?;
        let context =
            runtime.decode_attention_f32_cached(&q_rope, &cache, config.num_attention_heads)?;
        let gated_context_heads = runtime.sigmoid_mul_f32(&q_gate, &context)?;
        let gated_context =
            gated_context_heads.reshape([1, config.num_attention_heads * config.head_dim])?;
        let attention = runtime.linear_q4_fused(&gated_context, &weights.o_proj, None)?;
        let attention_residual = runtime.add_f32(&input, &attention)?;
        let mlp_input = runtime.rms_norm_f32(
            &attention_residual,
            &weights.post_attention_layernorm_weight,
            config.rms_norm_epsilon,
        )?;

        Ok(Self {
            input,
            attention_input,
            q_and_gate,
            q_raw,
            q_gate,
            q,
            k_raw,
            k,
            q_rope,
            cache,
            context,
            gated_context,
            attention,
            attention_residual,
            mlp_input,
        })
    }
}

struct LinearPrefillBenchWeights<'rt> {
    in_proj_qkv: MetalQ4AffineMatrix<'rt>,
    in_proj_z: MetalQ4AffineMatrix<'rt>,
    in_proj_a: MetalQ4AffineMatrix<'rt>,
    in_proj_b: MetalQ4AffineMatrix<'rt>,
    out_proj: MetalQ4AffineMatrix<'rt>,
    mlp_gate_proj: MetalQ4AffineMatrix<'rt>,
    mlp_up_proj: MetalQ4AffineMatrix<'rt>,
    mlp_down_proj: MetalQ4AffineMatrix<'rt>,
    input_layernorm_weight: Tensor<'rt>,
    post_attention_layernorm_weight: Tensor<'rt>,
    a_log: Tensor<'rt>,
    conv1d_weight: Tensor<'rt>,
    dt_bias: Tensor<'rt>,
    linear_attn_norm_weight: Tensor<'rt>,
    q_norm_weight: Tensor<'rt>,
    k_norm_weight: Tensor<'rt>,
}

impl<'rt> LinearPrefillBenchWeights<'rt> {
    fn upload(
        runtime: &'rt MetalRuntime,
        layer: &QwenMlxLinearAttentionLayerWeights,
        config: &QwenLinearAttentionConfig,
    ) -> Result<Self> {
        let inv_scale = (config.key_head_dim as f32).sqrt().recip();
        Ok(Self {
            in_proj_qkv: runtime.upload_q4_affine(&layer.q4.in_proj_qkv.matrix)?,
            in_proj_z: runtime.upload_q4_affine(&layer.q4.in_proj_z.matrix)?,
            in_proj_a: runtime.upload_q4_affine(&layer.q4.in_proj_a.matrix)?,
            in_proj_b: runtime.upload_q4_affine(&layer.q4.in_proj_b.matrix)?,
            out_proj: runtime.upload_q4_affine(&layer.q4.out_proj.matrix)?,
            mlp_gate_proj: runtime.upload_q4_affine(&layer.q4.mlp.gate_proj.matrix)?,
            mlp_up_proj: runtime.upload_q4_affine(&layer.q4.mlp.up_proj.matrix)?,
            mlp_down_proj: runtime.upload_q4_affine(&layer.q4.mlp.down_proj.matrix)?,
            input_layernorm_weight: runtime.tensor_from_f32_slice(
                [config.hidden_size],
                &layer.dense.input_layernorm_weight.values,
            )?,
            post_attention_layernorm_weight: runtime.tensor_from_f32_slice(
                [config.hidden_size],
                &layer.dense.post_attention_layernorm_weight.values,
            )?,
            a_log: runtime
                .tensor_from_f32_slice([config.num_value_heads], &layer.dense.a_log.values)?,
            conv1d_weight: runtime.tensor_from_f32_slice(
                [config.qkv_features, config.conv_kernel_dim, 1],
                &layer.dense.conv1d_weight.values,
            )?,
            dt_bias: runtime
                .tensor_from_f32_slice([config.num_value_heads], &layer.dense.dt_bias.values)?,
            linear_attn_norm_weight: runtime.tensor_from_f32_slice(
                [config.value_head_dim],
                &layer.dense.linear_attn_norm_weight.values,
            )?,
            q_norm_weight: runtime.tensor_from_f32_slice(
                [config.key_head_dim],
                &vec![inv_scale * inv_scale; config.key_head_dim],
            )?,
            k_norm_weight: runtime.tensor_from_f32_slice(
                [config.key_head_dim],
                &vec![inv_scale; config.key_head_dim],
            )?,
        })
    }
}

struct LinearPrefillBenchState<'rt> {
    input: Tensor<'rt>,
    attention_input: Tensor<'rt>,
    qkv: Tensor<'rt>,
    a: Tensor<'rt>,
    b: Tensor<'rt>,
    conv_out: Tensor<'rt>,
    q_raw: Tensor<'rt>,
    k_raw: Tensor<'rt>,
    q: Tensor<'rt>,
    k: Tensor<'rt>,
    v: Tensor<'rt>,
    y: Tensor<'rt>,
    normed: Tensor<'rt>,
    z_heads: Tensor<'rt>,
    gated: Tensor<'rt>,
    conv_history: Tensor<'rt>,
    recurrent_state: Tensor<'rt>,
    attention: Tensor<'rt>,
    attention_residual: Tensor<'rt>,
    mlp_input: Tensor<'rt>,
    mlp_gate: Tensor<'rt>,
    mlp_up: Tensor<'rt>,
    mlp_activated: Tensor<'rt>,
}

struct LinearAttentionBenchProjections<'rt> {
    qkv: Tensor<'rt>,
    z: Tensor<'rt>,
    a: Tensor<'rt>,
    b: Tensor<'rt>,
}

struct LinearDecodeBenchState<'rt> {
    input: Tensor<'rt>,
    attention_input: Tensor<'rt>,
    qkv: Tensor<'rt>,
    a: Tensor<'rt>,
    b: Tensor<'rt>,
    conv_history: Tensor<'rt>,
    recurrent_state: Tensor<'rt>,
    history_len: usize,
    conv_out: Tensor<'rt>,
    q_raw: Tensor<'rt>,
    k_raw: Tensor<'rt>,
    q: Tensor<'rt>,
    k: Tensor<'rt>,
    v: Tensor<'rt>,
    y: Tensor<'rt>,
    normed: Tensor<'rt>,
    z_heads: Tensor<'rt>,
    gated: Tensor<'rt>,
    attention: Tensor<'rt>,
    attention_residual: Tensor<'rt>,
    mlp_input: Tensor<'rt>,
}

impl<'rt> LinearPrefillBenchState<'rt> {
    fn prepare(
        runtime: &'rt MetalRuntime,
        model: &QwenMlxModelWeights,
        layer: &QwenMlxLinearAttentionLayerWeights,
        weights: &LinearPrefillBenchWeights<'rt>,
        config: &QwenLinearAttentionConfig,
        prefix: &[u32],
    ) -> Result<Self> {
        let input_values = qwen_mlx_embed_tokens_metal_fused(runtime, prefix, model)?;
        let input =
            runtime.tensor_from_f32_slice([prefix.len(), config.hidden_size], &input_values)?;
        let attention_input = runtime.rms_norm_f32(
            &input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        let qkv = runtime.linear_q4_fused(&attention_input, &weights.in_proj_qkv, None)?;
        let z = runtime.linear_q4_fused(&attention_input, &weights.in_proj_z, None)?;
        let a = runtime.linear_q4_fused(&attention_input, &weights.in_proj_a, None)?;
        let b = runtime.linear_q4_fused(&attention_input, &weights.in_proj_b, None)?;
        let conv_out = runtime.depthwise_causal_conv1d_silu_f32(&qkv, &weights.conv1d_weight)?;
        let (q_raw, k_raw, v) = runtime.split_qkv_f32(
            &conv_out,
            config.num_key_heads,
            config.num_value_heads,
            config.key_head_dim,
            config.value_head_dim,
        )?;
        let q = runtime.rms_norm_f32(&q_raw, &weights.q_norm_weight, 1.0e-6)?;
        let k = runtime.rms_norm_f32(&k_raw, &weights.k_norm_weight, 1.0e-6)?;
        let y = runtime.gated_delta_f32(
            GatedDeltaF32Inputs {
                q: &q,
                k: &k,
                v: &v,
                a: &a,
                b: &b,
                a_log: &weights.a_log,
                dt_bias: &weights.dt_bias,
            },
            GatedDeltaF32Dispatch {
                seq_len: prefix.len(),
                num_key_heads: config.num_key_heads,
                num_value_heads: config.num_value_heads,
                key_head_dim: config.key_head_dim,
                value_head_dim: config.value_head_dim,
            },
        )?;
        let normed = runtime.rms_norm_f32(
            &y,
            &weights.linear_attn_norm_weight,
            config.rms_norm_epsilon,
        )?;
        let z_heads = runtime.tensor_from_f32_slice(
            [prefix.len() * config.num_value_heads, config.value_head_dim],
            &z.read_f32()?,
        )?;
        let gated_heads = runtime.silu_mul_f32(&z_heads, &normed)?;
        let gated = runtime.tensor_from_f32_slice(
            [prefix.len(), config.value_features],
            &gated_heads.read_f32()?,
        )?;
        let conv_history = runtime.zeros_f32([config.conv_kernel_dim - 1, config.qkv_features])?;
        let recurrent_state = runtime.zeros_f32([
            config.num_value_heads * config.value_head_dim,
            config.key_head_dim,
        ])?;
        let attention = runtime.linear_q4_fused(&gated, &weights.out_proj, None)?;
        let attention_residual = runtime.add_f32(&input, &attention)?;
        let mlp_input = runtime.rms_norm_f32(
            &attention_residual,
            &weights.post_attention_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        let mlp_gate = runtime.linear_q4_fused(&mlp_input, &weights.mlp_gate_proj, None)?;
        let mlp_up = runtime.linear_q4_fused(&mlp_input, &weights.mlp_up_proj, None)?;
        let mlp_activated = runtime.silu_mul_f32(&mlp_gate, &mlp_up)?;
        std::hint::black_box(layer.q4.layer_index);
        Ok(Self {
            input,
            attention_input,
            qkv,
            a,
            b,
            conv_out,
            q_raw,
            k_raw,
            q,
            k,
            v,
            y,
            normed,
            z_heads,
            gated,
            conv_history,
            recurrent_state,
            attention,
            attention_residual,
            mlp_input,
            mlp_gate,
            mlp_up,
            mlp_activated,
        })
    }
}

impl<'rt> LinearDecodeBenchState<'rt> {
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        runtime: &'rt MetalRuntime,
        model: &QwenMlxModelWeights,
        layer: &QwenMlxLinearAttentionLayerWeights,
        weights: &LinearPrefillBenchWeights<'rt>,
        config: &QwenLinearAttentionConfig,
        prefix: &[u32],
        decode_token: u32,
    ) -> Result<Self> {
        let prefix_values = qwen_mlx_embed_tokens_metal_fused(runtime, prefix, model)?;
        let prefix_input =
            runtime.tensor_from_f32_slice([prefix.len(), config.hidden_size], &prefix_values)?;
        let prefix_attention_input = runtime.rms_norm_f32(
            &prefix_input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        let prefix_projections =
            linear_attention_bench_projections(runtime, &prefix_attention_input, weights)?;
        let prefix_conv_out = runtime
            .depthwise_causal_conv1d_silu_f32(&prefix_projections.qkv, &weights.conv1d_weight)?;
        let (prefix_q_raw, prefix_k_raw, prefix_v) = runtime.split_qkv_f32(
            &prefix_conv_out,
            config.num_key_heads,
            config.num_value_heads,
            config.key_head_dim,
            config.value_head_dim,
        )?;
        let prefix_q = runtime.rms_norm_f32(&prefix_q_raw, &weights.q_norm_weight, 1.0e-6)?;
        let prefix_k = runtime.rms_norm_f32(&prefix_k_raw, &weights.k_norm_weight, 1.0e-6)?;
        let recurrent_state = runtime.zeros_f32([
            config.num_value_heads * config.value_head_dim,
            config.key_head_dim,
        ])?;
        let prefill_y = runtime.gated_delta_f32_with_state(
            GatedDeltaWithStateF32Inputs {
                q: &prefix_q,
                k: &prefix_k,
                v: &prefix_v,
                a: &prefix_projections.a,
                b: &prefix_projections.b,
                a_log: &weights.a_log,
                dt_bias: &weights.dt_bias,
                state: &recurrent_state,
            },
            GatedDeltaF32Dispatch {
                seq_len: prefix.len(),
                num_key_heads: config.num_key_heads,
                num_value_heads: config.num_value_heads,
                key_head_dim: config.key_head_dim,
                value_head_dim: config.value_head_dim,
            },
        )?;
        std::hint::black_box(prefill_y);

        let conv_history = runtime.zeros_f32([config.conv_kernel_dim - 1, config.qkv_features])?;
        let history_len = prefix.len().min(config.conv_kernel_dim - 1);
        if history_len > 0 {
            runtime.copy_f32(
                &prefix_projections.qkv,
                &conv_history,
                (prefix.len() - history_len) * config.qkv_features,
                0,
                history_len * config.qkv_features,
            )?;
        }

        let input_values = qwen_mlx_embed_tokens_metal_fused(runtime, &[decode_token], model)?;
        let input = runtime.tensor_from_f32_slice([1, config.hidden_size], &input_values)?;
        let attention_input = runtime.rms_norm_f32(
            &input,
            &weights.input_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        let projections = linear_attention_bench_projections(runtime, &attention_input, weights)?;
        let conv_out = runtime.linear_attention_decode_conv1d_silu_f32(
            &projections.qkv,
            &conv_history,
            &weights.conv1d_weight,
            history_len,
        )?;
        let (q_raw, k_raw, v) = runtime.split_qkv_f32(
            &conv_out,
            config.num_key_heads,
            config.num_value_heads,
            config.key_head_dim,
            config.value_head_dim,
        )?;
        let q = runtime.rms_norm_f32(&q_raw, &weights.q_norm_weight, 1.0e-6)?;
        let k = runtime.rms_norm_f32(&k_raw, &weights.k_norm_weight, 1.0e-6)?;
        let y = runtime.gated_delta_step_f32(
            GatedDeltaStepF32Inputs {
                q: &q,
                k: &k,
                v: &v,
                a: &projections.a,
                b: &projections.b,
                a_log: &weights.a_log,
                dt_bias: &weights.dt_bias,
                state: &recurrent_state,
            },
            GatedDeltaStepF32Dispatch {
                num_key_heads: config.num_key_heads,
                num_value_heads: config.num_value_heads,
                key_head_dim: config.key_head_dim,
                value_head_dim: config.value_head_dim,
            },
        )?;
        let normed = runtime.rms_norm_f32(
            &y,
            &weights.linear_attn_norm_weight,
            config.rms_norm_epsilon,
        )?;
        let z_heads = projections
            .z
            .reshape([config.num_value_heads, config.value_head_dim])?;
        let gated_heads = runtime.silu_mul_f32(&z_heads, &normed)?;
        let gated = gated_heads.reshape([1, config.value_features])?;
        let attention = runtime.linear_q4_fused(&gated, &weights.out_proj, None)?;
        let attention_residual = runtime.add_f32(&input, &attention)?;
        let mlp_input = runtime.rms_norm_f32(
            &attention_residual,
            &weights.post_attention_layernorm_weight,
            config.rms_norm_epsilon,
        )?;
        std::hint::black_box(layer.q4.layer_index);
        Ok(Self {
            input,
            attention_input,
            qkv: projections.qkv,
            a: projections.a,
            b: projections.b,
            conv_history,
            recurrent_state,
            history_len,
            conv_out,
            q_raw,
            k_raw,
            q,
            k,
            v,
            y,
            normed,
            z_heads,
            gated,
            attention,
            attention_residual,
            mlp_input,
        })
    }
}

fn linear_attention_bench_projections<'rt>(
    runtime: &'rt MetalRuntime,
    input: &Tensor<'rt>,
    weights: &LinearPrefillBenchWeights<'rt>,
) -> Result<LinearAttentionBenchProjections<'rt>> {
    let mut outputs = runtime.linear_q4_fused_batch(
        input,
        &[
            &weights.in_proj_qkv,
            &weights.in_proj_z,
            &weights.in_proj_a,
            &weights.in_proj_b,
        ],
    )?;
    let b = pop_linear_attention_bench_projection(&mut outputs, "b")?;
    let a = pop_linear_attention_bench_projection(&mut outputs, "a")?;
    let z = pop_linear_attention_bench_projection(&mut outputs, "z")?;
    let qkv = pop_linear_attention_bench_projection(&mut outputs, "qkv")?;
    Ok(LinearAttentionBenchProjections { qkv, z, a, b })
}

fn pop_linear_attention_bench_projection<'rt>(
    outputs: &mut Vec<Tensor<'rt>>,
    name: &str,
) -> Result<Tensor<'rt>> {
    outputs.pop().ok_or_else(|| {
        RuntimeError::new(format!(
            "linear attention bench projection batch missing {name} output"
        ))
        .into()
    })
}

#[allow(clippy::too_many_arguments)]
fn linear_prefill_hydrate_host<'rt>(
    runtime: &'rt MetalRuntime,
    qkv: &Tensor<'rt>,
    k: &Tensor<'rt>,
    v: &Tensor<'rt>,
    a: &Tensor<'rt>,
    b: &Tensor<'rt>,
    layer: &QwenMlxLinearAttentionLayerWeights,
    config: &QwenLinearAttentionConfig,
    seq_len: usize,
) -> Result<(Tensor<'rt>, Tensor<'rt>)> {
    let qkv_values = qkv.read_f32()?;
    let k_values = k.read_f32()?;
    let v_values = v.read_f32()?;
    let a_values = a.read_f32()?;
    let b_values = b.read_f32()?;

    let repeat = config.num_value_heads / config.num_key_heads;
    let mut state =
        vec![0.0_f32; config.num_value_heads * config.value_head_dim * config.key_head_dim];
    for token in 0..seq_len {
        for value_head in 0..config.num_value_heads {
            let key_head = value_head / repeat;
            let a_value = a_values[token * config.num_value_heads + value_head];
            let b_value = b_values[token * config.num_value_heads + value_head];
            let g = (-(layer.dense.a_log.values[value_head].exp()
                * bench_softplus(a_value + layer.dense.dt_bias.values[value_head])))
            .exp();
            let beta = bench_sigmoid(b_value);

            for value_dim in 0..config.value_head_dim {
                for key_dim in 0..config.key_head_dim {
                    let state_index = (value_head * config.value_head_dim + value_dim)
                        * config.key_head_dim
                        + key_dim;
                    state[state_index] *= g;
                }
            }

            for value_dim in 0..config.value_head_dim {
                let mut kv_mem = 0.0_f32;
                for key_dim in 0..config.key_head_dim {
                    let state_index = (value_head * config.value_head_dim + value_dim)
                        * config.key_head_dim
                        + key_dim;
                    let k_index =
                        (token * config.num_key_heads + key_head) * config.key_head_dim + key_dim;
                    kv_mem += state[state_index] * k_values[k_index];
                }

                let v_index = (token * config.num_value_heads + value_head) * config.value_head_dim
                    + value_dim;
                let delta = (v_values[v_index] - kv_mem) * beta;
                for key_dim in 0..config.key_head_dim {
                    let state_index = (value_head * config.value_head_dim + value_dim)
                        * config.key_head_dim
                        + key_dim;
                    let k_index =
                        (token * config.num_key_heads + key_head) * config.key_head_dim + key_dim;
                    state[state_index] += k_values[k_index] * delta;
                }
            }
        }
    }

    let history_capacity = config.conv_kernel_dim - 1;
    let history_len = seq_len.min(history_capacity);
    let mut history = vec![0.0_f32; history_capacity * config.qkv_features];
    if history_len > 0 {
        let source_token_start = seq_len - history_len;
        let source_start = source_token_start * config.qkv_features;
        let source_end = seq_len * config.qkv_features;
        history[..history_len * config.qkv_features]
            .copy_from_slice(&qkv_values[source_start..source_end]);
    }

    let history_tensor =
        runtime.tensor_from_f32_slice([history_capacity, config.qkv_features], &history)?;
    let state_tensor = runtime.tensor_from_f32_slice(
        [
            config.num_value_heads * config.value_head_dim,
            config.key_head_dim,
        ],
        &state,
    )?;
    Ok((history_tensor, state_tensor))
}

fn bench_sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn bench_softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        (1.0 + value.exp()).ln()
    }
}

fn first_linear_layer(model: &QwenMlxModelWeights) -> Result<&QwenMlxLinearAttentionLayerWeights> {
    model
        .layers
        .iter()
        .find_map(|layer| match layer {
            QwenMlxLayerWeights::LinearAttention(layer) => Some(layer.as_ref()),
            QwenMlxLayerWeights::FullAttention(_) => None,
        })
        .ok_or_else(|| {
            RuntimeError::new(
                "linear-prefill-ops benchmark requires at least one linear_attention layer",
            )
            .into()
        })
}

fn first_full_layer(model: &QwenMlxModelWeights) -> Result<&QwenMlxFullAttentionLayerWeights> {
    model
        .layers
        .iter()
        .find_map(|layer| match layer {
            QwenMlxLayerWeights::LinearAttention(_) => None,
            QwenMlxLayerWeights::FullAttention(layer) => Some(layer.as_ref()),
        })
        .ok_or_else(|| {
            RuntimeError::new(
                "full attention ops benchmark requires at least one full_attention layer",
            )
            .into()
        })
}

fn load_partial_model(
    shards: &SafeTensorsShardSet,
    mut config: QwenMlxConfig,
    options: &SessionBenchOptions,
) -> Result<QwenMlxModelWeights> {
    let group_size = config.quantization.group_size;
    let bits = config.quantization.bits;
    let mut layers = Vec::new();
    let mut layer_types = Vec::new();

    if matches!(options.layer_mode(), LayerMode::Mixed | LayerMode::Linear) {
        layers.push(QwenMlxLayerWeights::LinearAttention(Box::new(
            QwenMlxLinearAttentionLayerWeights {
                q4: load_qwen_mlx_linear_attention_layer_q4_from_shards(
                    shards,
                    options.linear_layer(),
                    group_size,
                    bits,
                )?,
                dense: load_qwen_mlx_linear_attention_layer_dense_weights_from_shards(
                    shards,
                    options.linear_layer(),
                )?,
            },
        )));
        layer_types.push("linear_attention".to_string());
    }
    if matches!(options.layer_mode(), LayerMode::Mixed | LayerMode::Full) {
        layers.push(QwenMlxLayerWeights::FullAttention(Box::new(
            QwenMlxFullAttentionLayerWeights {
                q4: load_qwen_mlx_full_attention_layer_q4_from_shards(
                    shards,
                    options.full_layer(),
                    group_size,
                    bits,
                )?,
                dense: load_qwen_mlx_full_attention_layer_dense_weights_from_shards(
                    shards,
                    options.full_layer(),
                )?,
            },
        )));
        layer_types.push("full_attention".to_string());
    }
    config.text_config.num_hidden_layers = layer_types.len();
    config.text_config.layer_types = layer_types;

    Ok(QwenMlxModelWeights {
        embed_tokens: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            "language_model.model.embed_tokens",
            group_size,
            bits,
        )?,
        layers,
        norm_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            "language_model.model.norm.weight",
            SafeTensorDType::BF16,
        )?,
        config,
    })
}

fn find_snapshot_dir(options: &SessionBenchOptions) -> Result<PathBuf> {
    let root = options
        .model_dir()
        .map(Path::to_path_buf)
        .or_else(|| env::var_os("IRONSPARK_QWEN35_4B_MLX_DIR").map(PathBuf::from))
        .unwrap_or_else(default_qwen35_root);
    if is_snapshot_dir(&root) {
        return Ok(root);
    }
    let snapshots = root.join("snapshots");
    let mut candidates = fs::read_dir(&snapshots)
        .map_err(|error| {
            RuntimeError::new(format!(
                "failed to read snapshots directory {}: {error}",
                snapshots.display()
            ))
        })?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| is_snapshot_dir(path))
        .collect::<Vec<_>>();
    candidates.sort();
    candidates.into_iter().next().ok_or_else(|| {
        RuntimeError::new(format!(
            "no snapshot with config.json and model.safetensors.index.json under {}",
            root.display()
        ))
        .into()
    })
}

fn default_qwen35_root() -> PathBuf {
    PathBuf::from(env::var_os("HOME").expect("HOME must be set"))
        .join(".ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit")
}

fn is_snapshot_dir(path: &Path) -> bool {
    path.join("config.json").is_file() && path.join("model.safetensors.index.json").is_file()
}

fn token_ids(count: usize, offset: u32) -> Vec<u32> {
    (0..count).map(|index| offset + index as u32).collect()
}
