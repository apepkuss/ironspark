use std::collections::BTreeMap;
use std::env;
use std::path::Path;
use std::process::Command;

use ironspark_bench::{
    checkpoint_full_session_compare_usage, compare_session_records, BenchOutputFormat,
    CheckpointFullSessionCompareOptions, OperatorCompareOrder, SessionBenchResultRecord,
};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", checkpoint_full_session_compare_usage());
        return Ok(());
    }
    let options = CheckpointFullSessionCompareOptions::parse(args)?;
    for &full_layer in options.full_layers() {
        for &seq_len in options.seq_lens() {
            for &decode_len in options.decode_lens() {
                for (metal, mlxcpp) in
                    run_checkpoint_session_bench_pair(&options, full_layer, seq_len, decode_len)?
                {
                    let row = compare_session_records(&metal, &mlxcpp)?;
                    match options.output_format() {
                        BenchOutputFormat::Line => println!("{}", row.to_line()),
                        BenchOutputFormat::Json => println!("{}", row.to_json_line()?),
                    }
                }
            }
        }
    }
    Ok(())
}

fn run_checkpoint_session_bench_pair(
    options: &CheckpointFullSessionCompareOptions,
    full_layer: usize,
    seq_len: usize,
    decode_len: usize,
) -> Result<Vec<(SessionBenchResultRecord, SessionBenchResultRecord)>> {
    let mut metal_records = BTreeMap::<String, Vec<SessionBenchResultRecord>>::new();
    let mut mlxcpp_records = BTreeMap::<String, Vec<SessionBenchResultRecord>>::new();

    for repeat in 0..options.repeats() {
        let metal_first = match options.order() {
            OperatorCompareOrder::MetalFirst => true,
            OperatorCompareOrder::MlxcppFirst => false,
            OperatorCompareOrder::Balanced => repeat.is_multiple_of(2),
        };
        if metal_first {
            push_records(
                &mut metal_records,
                run_checkpoint_session_bench(session_bench_invocation(
                    options,
                    options.metal_bin(),
                    full_layer,
                    seq_len,
                    decode_len,
                ))?,
            );
            push_records(
                &mut mlxcpp_records,
                run_checkpoint_session_bench(session_bench_invocation(
                    options,
                    options.mlxcpp_bin(),
                    full_layer,
                    seq_len,
                    decode_len,
                ))?,
            );
        } else {
            push_records(
                &mut mlxcpp_records,
                run_checkpoint_session_bench(session_bench_invocation(
                    options,
                    options.mlxcpp_bin(),
                    full_layer,
                    seq_len,
                    decode_len,
                ))?,
            );
            push_records(
                &mut metal_records,
                run_checkpoint_session_bench(session_bench_invocation(
                    options,
                    options.metal_bin(),
                    full_layer,
                    seq_len,
                    decode_len,
                ))?,
            );
        }
    }

    let mut pairs = Vec::new();
    for (mode, metal) in metal_records {
        let mlxcpp = mlxcpp_records.remove(&mode).ok_or_else(|| {
            RuntimeError::new(format!("MLX C++ session bench did not emit mode {mode}"))
        })?;
        pairs.push((median_p50_record(metal), median_p50_record(mlxcpp)));
    }
    if !mlxcpp_records.is_empty() {
        let extra = mlxcpp_records.keys().cloned().collect::<Vec<_>>().join(",");
        return Err(RuntimeError::new(format!(
            "MLX C++ session bench emitted unmatched modes: {extra}"
        ))
        .into());
    }
    Ok(pairs)
}

fn push_records(
    records_by_mode: &mut BTreeMap<String, Vec<SessionBenchResultRecord>>,
    records: Vec<SessionBenchResultRecord>,
) {
    for record in records {
        records_by_mode
            .entry(record.mode().to_string())
            .or_default()
            .push(record);
    }
}

fn median_p50_record(mut records: Vec<SessionBenchResultRecord>) -> SessionBenchResultRecord {
    records.sort_by(|left, right| left.latency_us().p50.total_cmp(&right.latency_us().p50));
    records[records.len() / 2].clone()
}

struct SessionBenchInvocation<'a> {
    bin: &'a Path,
    model_dir: &'a Path,
    full_layer: usize,
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    output_mode: &'a str,
    warmup_iters: usize,
    measure_iters: usize,
}

fn session_bench_invocation<'a>(
    options: &'a CheckpointFullSessionCompareOptions,
    bin: &'a Path,
    full_layer: usize,
    seq_len: usize,
    decode_len: usize,
) -> SessionBenchInvocation<'a> {
    SessionBenchInvocation {
        bin,
        model_dir: options.model_dir(),
        full_layer,
        seq_len,
        decode_len,
        max_seq_len: options.max_seq_len(),
        output_mode: options.output_mode(),
        warmup_iters: options.warmup_iters(),
        measure_iters: options.measure_iters(),
    }
}

fn run_checkpoint_session_bench(
    invocation: SessionBenchInvocation<'_>,
) -> Result<Vec<SessionBenchResultRecord>> {
    let output = Command::new(invocation.bin)
        .arg("--model-dir")
        .arg(invocation.model_dir)
        .arg("--full-layer")
        .arg(invocation.full_layer.to_string())
        .arg("--seq-len")
        .arg(invocation.seq_len.to_string())
        .arg("--decode-len")
        .arg(invocation.decode_len.to_string())
        .arg("--max-seq-len")
        .arg(invocation.max_seq_len.to_string())
        .arg("--output-mode")
        .arg(invocation.output_mode)
        .arg("--warmup")
        .arg(invocation.warmup_iters.to_string())
        .arg("--iters")
        .arg(invocation.measure_iters.to_string())
        .arg("--format")
        .arg("json")
        .output()
        .map_err(|error| {
            RuntimeError::new(format!(
                "failed to run checkpoint full session bench {}: {error}",
                invocation.bin.display()
            ))
        })?;

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(RuntimeError::new(format!(
            "checkpoint full session bench {} failed with status {}: stdout={stdout:?} stderr={stderr:?}",
            invocation.bin.display(),
            output.status
        ))
        .into());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let records = stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(SessionBenchResultRecord::from_json_line)
        .collect::<Result<Vec<_>>>()?;
    if records.is_empty() {
        return Err(RuntimeError::new(format!(
            "checkpoint full session bench {} printed no JSON records",
            invocation.bin.display()
        ))
        .into());
    }
    Ok(records)
}
