use ironspark_qwen::session_bench::{BenchSuite, LayerMode, OutputMode, SessionBenchOptions};

#[test]
fn session_bench_options_parse_defaults_and_overrides() {
    let default = SessionBenchOptions::parse(["session_bench"]).expect("parse defaults");
    assert_eq!(default.seq_len(), 4);
    assert_eq!(default.decode_len(), 4);
    assert_eq!(default.max_seq_len(), 16);
    assert_eq!(default.warmup_iters(), 1);
    assert_eq!(default.measure_iters(), 3);
    assert_eq!(default.linear_layer(), 0);
    assert_eq!(default.full_layer(), 3);
    assert_eq!(default.bench_suite(), BenchSuite::Session);
    assert_eq!(default.layer_mode(), LayerMode::Mixed);
    assert_eq!(default.output_mode(), OutputMode::Logits);
    assert_eq!(
        default.shape(),
        "seq=4 decode=4 max_seq=16 layers=linear0,full3"
    );

    let parsed = SessionBenchOptions::parse([
        "session_bench",
        "--seq-len",
        "8",
        "--decode-len",
        "2",
        "--max-seq-len",
        "12",
        "--warmup-iters",
        "2",
        "--measure-iters",
        "5",
        "--linear-layer",
        "4",
        "--full-layer",
        "7",
        "--layer-mode",
        "linear",
        "--output-mode",
        "hidden",
        "--bench-suite",
        "linear-decode-ops",
        "--model-dir",
        "/tmp/qwen",
    ])
    .expect("parse overrides");

    assert_eq!(parsed.seq_len(), 8);
    assert_eq!(parsed.decode_len(), 2);
    assert_eq!(parsed.max_seq_len(), 12);
    assert_eq!(parsed.warmup_iters(), 2);
    assert_eq!(parsed.measure_iters(), 5);
    assert_eq!(parsed.linear_layer(), 4);
    assert_eq!(parsed.full_layer(), 7);
    assert_eq!(parsed.bench_suite(), BenchSuite::LinearDecodeOps);
    assert_eq!(parsed.layer_mode(), LayerMode::Linear);
    assert_eq!(parsed.output_mode(), OutputMode::Hidden);
    assert_eq!(
        parsed.shape(),
        "seq=8 decode=2 max_seq=12 layers=linear4 output=hidden"
    );
    assert_eq!(
        parsed.model_dir().expect("model dir").to_str(),
        Some("/tmp/qwen")
    );

    let parsed = SessionBenchOptions::parse([
        "session_bench",
        "--bench-suite",
        "full-prefill-ops",
        "--layer-mode",
        "full",
    ])
    .expect("parse full prefill ops suite");
    assert_eq!(parsed.bench_suite(), BenchSuite::FullPrefillOps);
    assert_eq!(parsed.layer_mode(), LayerMode::Full);

    let parsed = SessionBenchOptions::parse([
        "session_bench",
        "--bench-suite",
        "full-prefill-profile",
        "--layer-mode",
        "full",
    ])
    .expect("parse full prefill profile suite");
    assert_eq!(parsed.bench_suite(), BenchSuite::FullPrefillProfile);
    assert_eq!(parsed.layer_mode(), LayerMode::Full);

    let parsed = SessionBenchOptions::parse([
        "session_bench",
        "--bench-suite",
        "full-decode-ops",
        "--layer-mode",
        "full",
    ])
    .expect("parse full decode ops suite");
    assert_eq!(parsed.bench_suite(), BenchSuite::FullDecodeOps);
    assert_eq!(parsed.layer_mode(), LayerMode::Full);

    let parsed = SessionBenchOptions::parse([
        "session_bench",
        "--seq-len",
        "8",
        "--decode-len",
        "2",
        "--max-seq-len",
        "12",
        "--full-layer",
        "7",
        "--layer-mode",
        "full",
    ])
    .expect("parse full layer mode");

    assert_eq!(parsed.layer_mode(), LayerMode::Full);
    assert_eq!(parsed.shape(), "seq=8 decode=2 max_seq=12 layers=full7");

    let parsed = SessionBenchOptions::parse([
        "session_bench",
        "--seq-len",
        "8",
        "--decode-len",
        "2",
        "--max-seq-len",
        "12",
        "--output-mode",
        "last-logits",
    ])
    .expect("parse last logits output mode");

    assert_eq!(parsed.output_mode(), OutputMode::LastLogits);
    assert_eq!(
        parsed.shape(),
        "seq=8 decode=2 max_seq=12 layers=linear0,full3 output=last-logits"
    );
}

#[test]
fn session_bench_options_reject_invalid_counts() {
    let error = SessionBenchOptions::parse(["session_bench", "--measure-iters", "0"])
        .expect_err("zero measure iters should fail");
    assert!(
        error.to_string().contains("measure-iters must be > 0"),
        "unexpected error: {error}"
    );

    let error = SessionBenchOptions::parse([
        "session_bench",
        "--seq-len",
        "8",
        "--decode-len",
        "9",
        "--max-seq-len",
        "16",
    ])
    .expect_err("max seq len should cover prefix and decode");
    assert!(
        error.to_string().contains("max-seq-len"),
        "unexpected error: {error}"
    );

    let error = SessionBenchOptions::parse(["session_bench", "--layer-mode", "dense"])
        .expect_err("unknown layer mode should fail");
    assert!(
        error.to_string().contains("layer-mode must be one of"),
        "unexpected error: {error}"
    );

    let error = SessionBenchOptions::parse(["session_bench", "--output-mode", "tokens"])
        .expect_err("unknown output mode should fail");
    assert!(
        error.to_string().contains("output-mode must be one of"),
        "unexpected error: {error}"
    );

    let error = SessionBenchOptions::parse(["session_bench", "--bench-suite", "ops"])
        .expect_err("unknown bench suite should fail");
    assert!(
        error.to_string().contains("bench-suite must be one of"),
        "unexpected error: {error}"
    );
}
