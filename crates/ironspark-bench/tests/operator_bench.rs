use std::path::Path;
use std::time::Duration;

use ironspark_bench::{
    compare_layer_records, compare_operator_records, compare_session_records,
    estimate_current_metal_q4_linear_attribution, q4_linear_workload, session_bench_timing_scope,
    BenchOutputFormat, BenchResultRecord, CheckpointFullSessionBenchOptions,
    CheckpointFullSessionCompareOptions, CheckpointLayerBenchOptions, CheckpointLayerBenchSuite,
    CheckpointLayerCompareOptions, CheckpointMixedSessionBenchOptions,
    CheckpointMixedSessionCompareOptions, CheckpointOperatorCompareOptions,
    CheckpointQ4LinearBenchOptions, DenseMetalOperator, DenseOperatorBenchOptions, LatencyRecord,
    LayerBenchResultRecord, MetalOperatorBenchOptions, MetalQ4Kernel,
    MixedSessionBenchResultRecord, MixedSessionBenchShape, OperatorCompareOptions,
    OperatorCompareOrder, Q4LinearShape, SessionBenchResultRecord, SessionBenchTimingScope,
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
    assert_eq!(options.kernel(), MetalQ4Kernel::Optimized);
    assert_eq!(options.bench_config(), BenchConfig::new(3, 11));
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}

#[test]
fn metal_operator_bench_options_parse_baseline_kernel() {
    let options = MetalOperatorBenchOptions::parse([
        "metal_operator_bench",
        "--shape",
        "qwen35_hidden",
        "--kernel",
        "baseline",
    ])
    .expect("parse baseline kernel");

    assert_eq!(options.kernel(), MetalQ4Kernel::Baseline);
}

#[test]
fn checkpoint_q4_linear_bench_options_parse_model_tensor_and_kernel() {
    let options = CheckpointQ4LinearBenchOptions::parse([
        "checkpoint_q4_linear_bench",
        "--model-dir",
        "/tmp/qwen",
        "--tensor",
        "language_model.model.layers.3.mlp.gate_proj",
        "--batch",
        "4",
        "--kernel",
        "qmv-fast",
        "--warmup",
        "7",
        "--iters",
        "11",
        "--format",
        "json",
    ])
    .expect("parse checkpoint bench options");

    assert_eq!(options.model_dir(), Path::new("/tmp/qwen"));
    assert_eq!(
        options.tensor_name(),
        "language_model.model.layers.3.mlp.gate_proj"
    );
    assert_eq!(options.batch_size(), 4);
    assert_eq!(options.kernel(), MetalQ4Kernel::QmvFast);
    assert_eq!(options.bench_config(), BenchConfig::new(7, 11));
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}

#[test]
fn checkpoint_operator_compare_options_parse_tensors_batches_and_bins() {
    let options = CheckpointOperatorCompareOptions::parse([
        "checkpoint_operator_compare",
        "--metal-bin",
        "target/release/checkpoint_q4_linear_bench",
        "--mlxcpp-bin",
        "target/mlxcpp_operator_bench/mlxcpp_operator_bench",
        "--model-dir",
        "/tmp/qwen",
        "--tensor",
        "language_model.model.layers.3.mlp.gate_proj",
        "--tensor",
        "language_model.model.layers.3.mlp.down_proj",
        "--batch",
        "1,4",
        "--warmup",
        "5",
        "--iters",
        "9",
        "--order",
        "balanced",
        "--repeats",
        "3",
    ])
    .expect("parse checkpoint compare options");

    assert_eq!(options.model_dir(), Path::new("/tmp/qwen"));
    assert_eq!(
        options.tensors(),
        &[
            "language_model.model.layers.3.mlp.gate_proj".to_string(),
            "language_model.model.layers.3.mlp.down_proj".to_string(),
        ]
    );
    assert_eq!(options.batches(), &[1, 4]);
    assert_eq!(options.warmup_iters(), 5);
    assert_eq!(options.measure_iters(), 9);
    assert_eq!(options.order(), &OperatorCompareOrder::Balanced);
    assert_eq!(options.repeats(), 3);
}

#[test]
fn checkpoint_layer_bench_options_parse_model_layer_seq_len_and_json() {
    let options = CheckpointLayerBenchOptions::parse([
        "checkpoint_full_attention_layer_bench",
        "--model-dir",
        "/tmp/qwen",
        "--suite",
        "prefill-ops",
        "--layer",
        "7",
        "--seq-len",
        "4",
        "--warmup",
        "2",
        "--iters",
        "9",
        "--format",
        "json",
    ])
    .expect("parse checkpoint layer bench options");

    assert_eq!(options.model_dir(), Path::new("/tmp/qwen"));
    assert_eq!(options.suite(), CheckpointLayerBenchSuite::PrefillOps);
    assert_eq!(options.layer(), 7);
    assert_eq!(options.seq_len(), 4);
    assert_eq!(options.bench_config(), BenchConfig::new(2, 9));
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}

#[test]
fn checkpoint_layer_compare_options_parse_layers_seq_lens_and_bins() {
    let options = CheckpointLayerCompareOptions::parse([
        "checkpoint_layer_compare",
        "--metal-bin",
        "target/release/checkpoint_full_attention_layer_bench",
        "--mlxcpp-bin",
        "target/mlxcpp_operator_bench/mlxcpp_full_attention_layer_bench",
        "--model-dir",
        "/tmp/qwen",
        "--suite",
        "all",
        "--layer",
        "3,7",
        "--seq-len",
        "2,4",
        "--warmup",
        "5",
        "--iters",
        "11",
        "--order",
        "balanced",
        "--repeats",
        "3",
        "--format",
        "json",
    ])
    .expect("parse checkpoint layer compare options");

    assert_eq!(
        options.metal_bin().to_string_lossy(),
        "target/release/checkpoint_full_attention_layer_bench"
    );
    assert_eq!(
        options.mlxcpp_bin().to_string_lossy(),
        "target/mlxcpp_operator_bench/mlxcpp_full_attention_layer_bench"
    );
    assert_eq!(options.model_dir(), Path::new("/tmp/qwen"));
    assert_eq!(options.suite(), CheckpointLayerBenchSuite::All);
    assert_eq!(options.layers(), &[3, 7]);
    assert_eq!(options.seq_lens(), &[2, 4]);
    assert_eq!(options.warmup_iters(), 5);
    assert_eq!(options.measure_iters(), 11);
    assert_eq!(options.order(), &OperatorCompareOrder::Balanced);
    assert_eq!(options.repeats(), 3);
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}

#[test]
fn checkpoint_full_session_bench_options_parse_full_layer_session_matrix() {
    let options = CheckpointFullSessionBenchOptions::parse([
        "checkpoint_full_session_bench",
        "--model-dir",
        "/tmp/qwen",
        "--full-layer",
        "7",
        "--seq-len",
        "4",
        "--decode-len",
        "2",
        "--max-seq-len",
        "12",
        "--output-mode",
        "last-logits",
        "--warmup",
        "2",
        "--iters",
        "9",
        "--format",
        "json",
    ])
    .expect("parse checkpoint full session bench options");

    assert_eq!(options.model_dir(), Path::new("/tmp/qwen"));
    assert_eq!(options.full_layer(), 7);
    assert_eq!(options.seq_len(), 4);
    assert_eq!(options.decode_len(), 2);
    assert_eq!(options.max_seq_len(), 12);
    assert_eq!(options.output_mode(), "last-logits");
    assert_eq!(options.bench_config(), BenchConfig::new(2, 9));
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}

#[test]
fn checkpoint_full_session_compare_options_parse_seq_decode_and_bins() {
    let options = CheckpointFullSessionCompareOptions::parse([
        "checkpoint_full_session_compare",
        "--metal-bin",
        "target/release/checkpoint_full_session_bench",
        "--mlxcpp-bin",
        "target/mlxcpp_operator_bench/mlxcpp_full_session_bench",
        "--model-dir",
        "/tmp/qwen",
        "--full-layer",
        "3,7",
        "--seq-len",
        "2,4",
        "--decode-len",
        "1,2",
        "--max-seq-len",
        "16",
        "--output-mode",
        "hidden",
        "--warmup",
        "5",
        "--iters",
        "11",
        "--order",
        "balanced",
        "--repeats",
        "3",
        "--format",
        "json",
    ])
    .expect("parse checkpoint full session compare options");

    assert_eq!(
        options.metal_bin().to_string_lossy(),
        "target/release/checkpoint_full_session_bench"
    );
    assert_eq!(
        options.mlxcpp_bin().to_string_lossy(),
        "target/mlxcpp_operator_bench/mlxcpp_full_session_bench"
    );
    assert_eq!(options.model_dir(), Path::new("/tmp/qwen"));
    assert_eq!(options.full_layers(), &[3, 7]);
    assert_eq!(options.seq_lens(), &[2, 4]);
    assert_eq!(options.decode_lens(), &[1, 2]);
    assert_eq!(options.max_seq_len(), 16);
    assert_eq!(options.output_mode(), "hidden");
    assert_eq!(options.warmup_iters(), 5);
    assert_eq!(options.measure_iters(), 11);
    assert_eq!(options.order(), &OperatorCompareOrder::Balanced);
    assert_eq!(options.repeats(), 3);
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}

#[test]
fn session_prefill_decode_uses_reused_session_timing_scope() {
    assert_eq!(
        session_bench_timing_scope("session_prefill_decode"),
        Some(SessionBenchTimingScope::ReuseSession)
    );
    assert_eq!(
        session_bench_timing_scope("session_decode"),
        Some(SessionBenchTimingScope::DecodeOnly)
    );
}

#[test]
fn checkpoint_mixed_session_bench_options_parse_layer_count_and_output_mode() {
    let options = CheckpointMixedSessionBenchOptions::parse([
        "checkpoint_mixed_session_bench",
        "--model-dir",
        "/tmp/qwen",
        "--layer-count",
        "8",
        "--seq-len",
        "4",
        "--decode-len",
        "2",
        "--max-seq-len",
        "16",
        "--output-mode",
        "last-logits",
        "--warmup",
        "2",
        "--iters",
        "9",
        "--format",
        "json",
    ])
    .expect("parse checkpoint mixed session bench options");

    assert_eq!(options.model_dir(), Path::new("/tmp/qwen"));
    assert_eq!(options.layer_count(), 8);
    assert_eq!(options.seq_len(), 4);
    assert_eq!(options.decode_len(), 2);
    assert_eq!(options.max_seq_len(), 16);
    assert_eq!(options.output_mode(), "last-logits");
    assert_eq!(options.bench_config(), BenchConfig::new(2, 9));
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}

#[test]
fn checkpoint_mixed_session_bench_options_parse_mode_filter() {
    let options = CheckpointMixedSessionBenchOptions::parse([
        "checkpoint_mixed_session_bench",
        "--model-dir",
        "/tmp/qwen",
        "--mode",
        "session_batched_prefill,session_decode",
    ])
    .expect("parse checkpoint mixed session bench mode filter");

    assert_eq!(
        options.modes(),
        &["session_batched_prefill", "session_decode"]
    );
}

#[test]
fn checkpoint_mixed_session_compare_options_parse_layer_counts_and_bins() {
    let options = CheckpointMixedSessionCompareOptions::parse([
        "checkpoint_mixed_session_compare",
        "--metal-bin",
        "target/release/checkpoint_mixed_session_bench",
        "--mlxcpp-bin",
        "target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench",
        "--model-dir",
        "/tmp/qwen",
        "--layer-count",
        "4,8",
        "--seq-len",
        "2,4",
        "--decode-len",
        "1,2",
        "--max-seq-len",
        "16",
        "--output-mode",
        "hidden",
        "--warmup",
        "5",
        "--iters",
        "11",
        "--order",
        "balanced",
        "--repeats",
        "3",
        "--format",
        "json",
    ])
    .expect("parse checkpoint mixed session compare options");

    assert_eq!(
        options.metal_bin().to_string_lossy(),
        "target/release/checkpoint_mixed_session_bench"
    );
    assert_eq!(
        options.mlxcpp_bin().to_string_lossy(),
        "target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench"
    );
    assert_eq!(options.model_dir(), Path::new("/tmp/qwen"));
    assert_eq!(options.layer_counts(), &[4, 8]);
    assert_eq!(options.seq_lens(), &[2, 4]);
    assert_eq!(options.decode_lens(), &[1, 2]);
    assert_eq!(options.max_seq_len(), 16);
    assert_eq!(options.output_mode(), "hidden");
    assert_eq!(options.warmup_iters(), 5);
    assert_eq!(options.measure_iters(), 11);
    assert_eq!(options.order(), &OperatorCompareOrder::Balanced);
    assert_eq!(options.repeats(), 3);
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}

#[test]
fn checkpoint_mixed_session_compare_options_parse_mode_filter() {
    let options = CheckpointMixedSessionCompareOptions::parse([
        "checkpoint_mixed_session_compare",
        "--model-dir",
        "/tmp/qwen",
        "--mode",
        "session_batched_prefill,session_prefill_decode",
    ])
    .expect("parse checkpoint mixed session compare mode filter");

    assert_eq!(
        options.modes(),
        &["session_batched_prefill", "session_prefill_decode"]
    );
}

#[test]
fn checkpoint_mixed_session_options_reject_unknown_mode_filter() {
    let error = CheckpointMixedSessionBenchOptions::parse([
        "checkpoint_mixed_session_bench",
        "--model-dir",
        "/tmp/qwen",
        "--mode",
        "session_magic",
    ])
    .expect_err("unknown mixed session mode should fail");

    assert!(
        error.to_string().contains("unknown mixed session mode"),
        "unexpected error: {error}"
    );
}

#[test]
fn mixed_session_record_serializes_layer_plan() {
    let result = BenchResult::from_samples(
        BenchCase::new("qwen_mixed_session", "session_prefill_decode", "layers=4"),
        BenchConfig::new(1, 1),
        WorkloadEstimate::new(),
        &[Duration::from_micros(42)],
    )
    .expect("bench result");

    let record = MixedSessionBenchResultRecord::from_runtime_result(
        "metal-ironspark",
        MixedSessionBenchShape::new(4, "linear,linear,linear,full", 2, 1, 8, "hidden"),
        &result,
    );

    let json = record
        .to_json_line()
        .expect("serialize mixed session record");
    assert!(json.contains("\"layer_count\":4"));
    assert!(json.contains("\"layer_plan\":\"linear,linear,linear,full\""));
}

#[test]
fn dense_operator_bench_options_parse_attention_profile_and_json() {
    let options = DenseOperatorBenchOptions::parse([
        "metal_dense_operator_bench",
        "--op",
        "decode-attention-cached",
        "--seq-len",
        "8",
        "--kv-len",
        "128",
        "--warmup",
        "7",
        "--iters",
        "33",
        "--format",
        "json",
    ])
    .expect("parse dense operator bench options");

    assert_eq!(options.op(), DenseMetalOperator::DecodeAttentionCached);
    assert_eq!(options.seq_len(), 8);
    assert_eq!(options.kv_len(), 128);
    assert_eq!(options.bench_config().warmup_iters(), 7);
    assert_eq!(options.bench_config().measure_iters(), 33);
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}

#[test]
fn dense_operator_bench_options_parse_f16_causal_attention_profile() {
    let options = DenseOperatorBenchOptions::parse([
        "metal_dense_operator_bench",
        "--op",
        "causal-attention-f16",
        "--seq-len",
        "4096",
    ])
    .expect("parse f16 causal attention operator");

    assert_eq!(options.op(), DenseMetalOperator::CausalAttentionF16);
    assert_eq!(options.seq_len(), 4096);

    let from_f32_options = DenseOperatorBenchOptions::parse([
        "metal_dense_operator_bench",
        "--op",
        "causal-attention-f16-from-f32",
        "--seq-len",
        "4096",
    ])
    .expect("parse f16 causal attention from f32 operator");

    assert_eq!(
        from_f32_options.op(),
        DenseMetalOperator::CausalAttentionF16FromF32
    );
    assert_eq!(from_f32_options.seq_len(), 4096);

    let native_options = DenseOperatorBenchOptions::parse([
        "metal_dense_operator_bench",
        "--op",
        "causal-attention-f16-native",
        "--seq-len",
        "4096",
    ])
    .expect("parse native f16 causal attention operator");

    assert_eq!(
        native_options.op(),
        DenseMetalOperator::CausalAttentionF16Native
    );
    assert_eq!(native_options.seq_len(), 4096);
}

#[test]
fn dense_operator_bench_options_parse_f16_flash_causal_attention_profile() {
    let options = DenseOperatorBenchOptions::parse([
        "metal_dense_operator_bench",
        "--op",
        "causal-attention-f16-flash",
        "--seq-len",
        "8192",
    ])
    .expect("parse flash f16 causal attention operator");

    assert_eq!(options.op(), DenseMetalOperator::CausalAttentionF16Flash);
    assert_eq!(options.op().as_str(), "causal-attention-f16-flash");
    assert_eq!(options.seq_len(), 8192);
}

#[test]
fn dense_operator_bench_options_default_to_all_qwen_profiles() {
    let options = DenseOperatorBenchOptions::parse(["metal_dense_operator_bench"])
        .expect("parse default dense operator bench options");

    assert_eq!(options.op(), DenseMetalOperator::All);
    assert_eq!(options.seq_len(), 4);
    assert_eq!(options.kv_len(), 128);
    assert_eq!(options.output_format(), BenchOutputFormat::Line);
}

#[test]
fn operator_compare_options_parse_mlx_first_order() {
    let options = OperatorCompareOptions::parse([
        "operator_compare",
        "--shape",
        "qwen35_hidden",
        "--batch",
        "1,4",
        "--order",
        "mlx-first",
        "--repeats",
        "3",
    ])
    .expect("parse operator compare options");

    assert_eq!(options.order(), &OperatorCompareOrder::MlxcppFirst);
    assert_eq!(options.repeats(), 3);
}

#[test]
fn operator_compare_options_parse_balanced_order() {
    let options = OperatorCompareOptions::parse([
        "operator_compare",
        "--shape",
        "qwen35_hidden",
        "--order",
        "balanced",
    ])
    .expect("parse operator compare options");

    assert_eq!(options.order(), &OperatorCompareOrder::Balanced);
    assert_eq!(options.repeats(), 1);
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
fn q4_linear_current_metal_attribution_matches_dispatch_topology() {
    let shape = Q4LinearShape::named("qwen35_hidden").expect("hidden shape");
    let attribution =
        estimate_current_metal_q4_linear_attribution(shape, 1).expect("metal attribution");

    assert_eq!(attribution.out_tile(), 16);
    assert_eq!(attribution.out_tile_count(), 160);
    assert_eq!(attribution.threadgroups(), 160);
    assert_eq!(attribution.threads_per_threadgroup(), 128);
    assert_eq!(attribution.reduction_steps(), 5);
    assert_eq!(attribution.barriers_per_threadgroup(), 0);
    assert_eq!(attribution.logical_workload_bytes(), 4_116_480);
    assert_eq!(attribution.kernel_input_load_bytes(), 6_553_600);
    assert_eq!(attribution.kernel_qweight_load_bytes(), 3_276_800);
    assert_eq!(attribution.kernel_qmetadata_load_bytes(), 3_276_800);
    assert_eq!(attribution.kernel_global_memory_bytes(), 13_117_440);
    assert_eq!(attribution.input_tile_reread_factor(), 640.0);
    assert_eq!(attribution.qweight_packed_load_factor(), 1.0);
    assert_eq!(attribution.qmetadata_load_factor(), 4.0);
    assert!(attribution.kernel_to_workload_bytes_factor() > 3.0);
}

#[test]
fn q4_linear_current_metal_attribution_exposes_batch_reloads() {
    let shape = Q4LinearShape::named("qwen35_hidden").expect("hidden shape");
    let attribution =
        estimate_current_metal_q4_linear_attribution(shape, 4).expect("metal attribution");

    assert_eq!(attribution.threadgroups(), 640);
    assert_eq!(attribution.kernel_input_load_bytes(), 26_214_400);
    assert_eq!(attribution.kernel_qweight_load_bytes(), 13_107_200);
    assert_eq!(attribution.kernel_qmetadata_load_bytes(), 13_107_200);
    assert_eq!(attribution.input_tile_reread_factor(), 640.0);
    assert_eq!(attribution.qweight_packed_load_factor(), 4.0);
    assert_eq!(attribution.qmetadata_load_factor(), 16.0);
    assert!(attribution.kernel_to_workload_bytes_factor() > 12.0);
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

#[test]
fn bench_result_record_deserializes_native_mlxcpp_json() {
    let record = BenchResultRecord::from_json_line(
        r#"{"backend":"mlxcpp-nax","op":"q4_linear","mode":"mlxcpp_nax_micro","shape":"[1,2560]xq4[2560,2560],g=64","shape_name":"qwen35_hidden","batch":1,"in_features":2560,"out_features":2560,"group_size":64,"warmup":0,"iters":1,"latency_us":{"mean":401.667,"min":401.667,"p50":401.667,"p95":401.667,"max":401.667},"gbps":10.248,"gflops":32.632}"#,
    )
    .expect("parse native mlxcpp record");

    assert_eq!(record.backend(), "mlxcpp-nax");
    assert_eq!(record.mode(), "mlxcpp_nax_micro");
    assert_eq!(record.shape_name(), "qwen35_hidden");
    assert_eq!(record.batch(), 1);
    assert_eq!(record.latency_us().p50, 401.667);
    assert_eq!(record.gflops(), Some(32.632));
}

#[test]
fn layer_bench_result_record_serializes_and_deserializes_backend_layer_shape() {
    let result = BenchResult::from_samples(
        BenchCase::new(
            "qwen_full_attention_block",
            "metal_fused",
            "layer=3 seq_len=2 hidden=2560",
        ),
        BenchConfig::new(1, 3),
        WorkloadEstimate::new(),
        &[
            Duration::from_micros(100),
            Duration::from_micros(120),
            Duration::from_micros(180),
        ],
    )
    .expect("bench result");

    let record =
        LayerBenchResultRecord::from_runtime_result("metal-ironspark", 3, 2, 2560, &result);
    let json = record.to_json_line().expect("serialize layer record");
    let parsed = LayerBenchResultRecord::from_json_line(&json).expect("parse layer record");

    assert_eq!(parsed.backend(), "metal-ironspark");
    assert_eq!(parsed.op(), "qwen_full_attention_block");
    assert_eq!(parsed.mode(), "metal_fused");
    assert_eq!(parsed.layer(), 3);
    assert_eq!(parsed.seq_len(), 2);
    assert_eq!(parsed.hidden_size(), 2560);
    assert_eq!(parsed.latency_us().p50, 120.0);
    assert!(parsed.to_line().contains("backend=metal-ironspark"));
}

#[test]
fn layer_compare_row_reports_metal_speedup_over_mlxcpp() {
    let metal = LayerBenchResultRecord::from_json_line(
        r#"{"backend":"metal-ironspark","op":"qwen_full_attention_block","mode":"metal_fused","shape":"layer=3 seq_len=2 hidden=2560","layer":3,"seq_len":2,"hidden_size":2560,"warmup":1,"iters":3,"latency_us":{"mean":100.0,"min":90.0,"p50":100.0,"p95":120.0,"max":120.0},"gbps":null,"gflops":null,"output_checksum":10.0,"output_abs_checksum":100.0}"#,
    )
    .expect("parse metal layer record");
    let mlxcpp = LayerBenchResultRecord::from_json_line(
        r#"{"backend":"mlxcpp-nax","op":"qwen_full_attention_block","mode":"mlxcpp_nax_fused","shape":"layer=3 seq_len=2 hidden=2560","layer":3,"seq_len":2,"hidden_size":2560,"warmup":1,"iters":3,"latency_us":{"mean":250.0,"min":220.0,"p50":200.0,"p95":300.0,"max":300.0},"gbps":null,"gflops":null,"output_checksum":10.5,"output_abs_checksum":100.0}"#,
    )
    .expect("parse mlxcpp layer record");

    let row = compare_layer_records(&metal, &mlxcpp).expect("compare layer records");

    assert_eq!(row.op(), "qwen_full_attention_block");
    assert_eq!(row.layer(), 3);
    assert_eq!(row.seq_len(), 2);
    assert_eq!(row.metal_p50_us(), 100.0);
    assert_eq!(row.mlxcpp_p50_us(), 200.0);
    assert_eq!(row.metal_speedup_vs_mlxcpp(), 2.0);
    assert!(row.to_line().contains("metal_speedup_vs_mlxcpp=2.000"));
    assert!(row.to_line().contains("output_checksum_abs_diff=0.500"));
}

#[test]
fn layer_compare_rejects_large_output_checksum_mismatch() {
    let metal = LayerBenchResultRecord::from_json_line(
        r#"{"backend":"metal-ironspark","op":"qwen_full_attention_block","mode":"metal_fused","shape":"layer=3 seq_len=2 hidden=2560","layer":3,"seq_len":2,"hidden_size":2560,"warmup":1,"iters":3,"latency_us":{"mean":100.0,"min":90.0,"p50":100.0,"p95":120.0,"max":120.0},"gbps":null,"gflops":null,"output_checksum":10.0,"output_abs_checksum":100.0}"#,
    )
    .expect("parse metal layer record");
    let mlxcpp = LayerBenchResultRecord::from_json_line(
        r#"{"backend":"mlxcpp-nax","op":"qwen_full_attention_block","mode":"mlxcpp_nax_fused","shape":"layer=3 seq_len=2 hidden=2560","layer":3,"seq_len":2,"hidden_size":2560,"warmup":1,"iters":3,"latency_us":{"mean":250.0,"min":220.0,"p50":200.0,"p95":300.0,"max":300.0},"gbps":null,"gflops":null,"output_checksum":20.0,"output_abs_checksum":100.0}"#,
    )
    .expect("parse mlxcpp layer record");

    let error = compare_layer_records(&metal, &mlxcpp).expect_err("checksum mismatch should fail");

    assert!(
        error.to_string().contains("layer output checksum mismatch"),
        "unexpected error: {error}"
    );
}

#[test]
fn session_compare_row_reports_metal_speedup_over_mlxcpp() {
    let metal = SessionBenchResultRecord::from_json_line(
        r#"{"backend":"metal-ironspark","op":"qwen_session","mode":"session_batched_prefill","shape":"seq=2 decode=1 max_seq=8 full3 output=hidden","full_layer":3,"seq_len":2,"decode_len":1,"max_seq_len":8,"output_mode":"hidden","warmup":1,"iters":3,"latency_us":{"mean":100.0,"min":90.0,"p50":100.0,"p95":120.0,"max":120.0},"gbps":null,"gflops":null,"output_checksum":10.0,"output_abs_checksum":100.0}"#,
    )
    .expect("parse metal session record");
    let mlxcpp = SessionBenchResultRecord::from_json_line(
        r#"{"backend":"mlxcpp-nax","op":"qwen_session","mode":"session_batched_prefill","shape":"seq=2 decode=1 max_seq=8 full3 output=hidden","full_layer":3,"seq_len":2,"decode_len":1,"max_seq_len":8,"output_mode":"hidden","warmup":1,"iters":3,"latency_us":{"mean":250.0,"min":220.0,"p50":200.0,"p95":300.0,"max":300.0},"gbps":null,"gflops":null,"output_checksum":10.5,"output_abs_checksum":100.0}"#,
    )
    .expect("parse mlxcpp session record");

    let row = compare_session_records(&metal, &mlxcpp).expect("compare session records");

    assert_eq!(row.mode(), "session_batched_prefill");
    assert_eq!(row.full_layer(), 3);
    assert_eq!(row.seq_len(), 2);
    assert_eq!(row.decode_len(), 1);
    assert_eq!(row.max_seq_len(), 8);
    assert_eq!(row.output_mode(), "hidden");
    assert_eq!(row.mlxcpp_p50_us(), 200.0);
    assert_eq!(row.metal_speedup_vs_mlxcpp(), 2.0);
    assert!(row.to_line().contains("metal_speedup_vs_mlxcpp=2.000"));
}

#[test]
fn operator_compare_row_reports_metal_speedup_over_mlxcpp() {
    let metal = BenchResultRecord::from_json_line(
        r#"{"backend":"metal-ironspark","op":"q4_linear","mode":"metal_micro","shape":"[1,2560]xq4[2560,2560],g=64","shape_name":"qwen35_hidden","batch":1,"in_features":2560,"out_features":2560,"group_size":64,"warmup":0,"iters":3,"latency_us":{"mean":100.0,"min":90.0,"p50":100.0,"p95":120.0,"max":120.0},"gbps":40.0,"gflops":120.0}"#,
    )
    .expect("parse metal record");
    let mlxcpp = BenchResultRecord::from_json_line(
        r#"{"backend":"mlxcpp-nax","op":"q4_linear","mode":"mlxcpp_nax_micro","shape":"[1,2560]xq4[2560,2560],g=64","shape_name":"qwen35_hidden","batch":1,"in_features":2560,"out_features":2560,"group_size":64,"warmup":0,"iters":3,"latency_us":{"mean":250.0,"min":220.0,"p50":200.0,"p95":300.0,"max":300.0},"gbps":20.0,"gflops":60.0}"#,
    )
    .expect("parse mlxcpp record");

    let row = compare_operator_records(&metal, &mlxcpp).expect("compare records");

    assert_eq!(row.shape_name(), "qwen35_hidden");
    assert_eq!(row.batch(), 1);
    assert_eq!(row.metal_p50_us(), 100.0);
    assert_eq!(row.mlxcpp_p50_us(), 200.0);
    assert_eq!(row.metal_speedup_vs_mlxcpp(), 2.0);
    assert_eq!(row.metal_attribution().threadgroups(), 160);
    assert_eq!(row.metal_attribution().qmetadata_load_factor(), 4.0);
    assert!(row.to_line().contains("metal_kernel_bytes_x_workload="));
}

#[test]
fn operator_compare_options_parse_shapes_batches_and_bins() {
    let options = OperatorCompareOptions::parse([
        "operator_compare",
        "--metal-bin",
        "target/release/metal_operator_bench",
        "--mlxcpp-bin",
        "target/mlxcpp_operator_bench/mlxcpp_operator_bench",
        "--shape",
        "qwen35_hidden",
        "--shape",
        "qwen35_mlp_up",
        "--batch",
        "1,4,16",
        "--warmup",
        "2",
        "--iters",
        "7",
        "--format",
        "json",
    ])
    .expect("parse compare options");

    assert_eq!(
        options.metal_bin().to_string_lossy(),
        "target/release/metal_operator_bench"
    );
    assert_eq!(
        options.mlxcpp_bin().to_string_lossy(),
        "target/mlxcpp_operator_bench/mlxcpp_operator_bench"
    );
    assert_eq!(
        options
            .shapes()
            .iter()
            .map(|shape| shape.name())
            .collect::<Vec<_>>(),
        ["qwen35_hidden", "qwen35_mlp_up"]
    );
    assert_eq!(options.batches(), &[1, 4, 16]);
    assert_eq!(options.warmup_iters(), 2);
    assert_eq!(options.measure_iters(), 7);
    assert_eq!(options.output_format(), BenchOutputFormat::Json);
}
