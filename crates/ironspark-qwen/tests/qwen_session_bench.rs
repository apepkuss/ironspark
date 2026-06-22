use ironspark_qwen::session_bench::SessionBenchOptions;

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
    assert_eq!(
        parsed.model_dir().expect("model dir").to_str(),
        Some("/tmp/qwen")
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
}
