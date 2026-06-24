use std::env;
use std::path::Path;
use std::process::Command;

use ironspark_bench::{
    checkpoint_mixed_session_compare_usage, compare_mixed_session_records, BenchOutputFormat,
    CheckpointMixedSessionCompareOptions, MixedSessionBenchResultRecord, OperatorCompareOrder,
};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", checkpoint_mixed_session_compare_usage());
        return Ok(());
    }

    let options = CheckpointMixedSessionCompareOptions::parse(args)?;
    for &layer_count in options.layer_counts() {
        for &seq_len in options.seq_lens() {
            for &decode_len in options.decode_lens() {
                for row in run_checkpoint_mixed_session_bench_pair(
                    &options,
                    layer_count,
                    seq_len,
                    decode_len,
                )? {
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

fn run_checkpoint_mixed_session_bench_pair(
    options: &CheckpointMixedSessionCompareOptions,
    layer_count: usize,
    seq_len: usize,
    decode_len: usize,
) -> Result<Vec<ironspark_bench::MixedSessionComparisonRow>> {
    let mut metal_records = Vec::new();
    let mut mlxcpp_records = Vec::new();
    for repeat in 0..options.repeats() {
        match options.order() {
            OperatorCompareOrder::MetalFirst => {
                metal_records.extend(run_checkpoint_mixed_session_bench(
                    mixed_session_bench_invocation(options, true, layer_count, seq_len, decode_len),
                )?);
                mlxcpp_records.extend(run_checkpoint_mixed_session_bench(
                    mixed_session_bench_invocation(
                        options,
                        false,
                        layer_count,
                        seq_len,
                        decode_len,
                    ),
                )?);
            }
            OperatorCompareOrder::MlxcppFirst => {
                mlxcpp_records.extend(run_checkpoint_mixed_session_bench(
                    mixed_session_bench_invocation(
                        options,
                        false,
                        layer_count,
                        seq_len,
                        decode_len,
                    ),
                )?);
                metal_records.extend(run_checkpoint_mixed_session_bench(
                    mixed_session_bench_invocation(options, true, layer_count, seq_len, decode_len),
                )?);
            }
            OperatorCompareOrder::Balanced => {
                if repeat % 2 == 0 {
                    metal_records.extend(run_checkpoint_mixed_session_bench(
                        mixed_session_bench_invocation(
                            options,
                            true,
                            layer_count,
                            seq_len,
                            decode_len,
                        ),
                    )?);
                    mlxcpp_records.extend(run_checkpoint_mixed_session_bench(
                        mixed_session_bench_invocation(
                            options,
                            false,
                            layer_count,
                            seq_len,
                            decode_len,
                        ),
                    )?);
                } else {
                    mlxcpp_records.extend(run_checkpoint_mixed_session_bench(
                        mixed_session_bench_invocation(
                            options,
                            false,
                            layer_count,
                            seq_len,
                            decode_len,
                        ),
                    )?);
                    metal_records.extend(run_checkpoint_mixed_session_bench(
                        mixed_session_bench_invocation(
                            options,
                            true,
                            layer_count,
                            seq_len,
                            decode_len,
                        ),
                    )?);
                }
            }
        }
    }

    let mut rows = Vec::new();
    for metal in &metal_records {
        let Some(mlxcpp) = mlxcpp_records.iter().find(|record| {
            record.mode() == metal.mode()
                && record.layer_count() == metal.layer_count()
                && record.layer_plan() == metal.layer_plan()
                && record.seq_len() == metal.seq_len()
                && record.decode_len() == metal.decode_len()
                && record.max_seq_len() == metal.max_seq_len()
                && record.output_mode() == metal.output_mode()
        }) else {
            return Err(RuntimeError::new(format!(
                "missing MLX C++ mixed session record for mode {} layer_count {} seq_len {} decode_len {} output_mode {}",
                metal.mode(),
                metal.layer_count(),
                metal.seq_len(),
                metal.decode_len(),
                metal.output_mode()
            ))
            .into());
        };
        rows.push(compare_mixed_session_records(metal, mlxcpp)?);
    }
    rows.sort_by(|lhs, rhs| lhs.mode().cmp(rhs.mode()));
    rows.dedup_by(|lhs, rhs| lhs.mode() == rhs.mode());
    Ok(rows)
}

struct MixedSessionBenchInvocation<'a> {
    bin: &'a Path,
    model_dir: &'a Path,
    layer_count: usize,
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    output_mode: &'a str,
    modes: &'a [String],
    warmup_iters: usize,
    measure_iters: usize,
}

fn mixed_session_bench_invocation<'a>(
    options: &'a CheckpointMixedSessionCompareOptions,
    metal: bool,
    layer_count: usize,
    seq_len: usize,
    decode_len: usize,
) -> MixedSessionBenchInvocation<'a> {
    MixedSessionBenchInvocation {
        bin: if metal {
            options.metal_bin()
        } else {
            options.mlxcpp_bin()
        },
        model_dir: options.model_dir(),
        layer_count,
        seq_len,
        decode_len,
        max_seq_len: options.max_seq_len(),
        output_mode: options.output_mode(),
        modes: options.modes(),
        warmup_iters: options.warmup_iters(),
        measure_iters: options.measure_iters(),
    }
}

fn run_checkpoint_mixed_session_bench(
    invocation: MixedSessionBenchInvocation<'_>,
) -> Result<Vec<MixedSessionBenchResultRecord>> {
    let output = Command::new(invocation.bin)
        .arg("--model-dir")
        .arg(invocation.model_dir)
        .arg("--layer-count")
        .arg(invocation.layer_count.to_string())
        .arg("--seq-len")
        .arg(invocation.seq_len.to_string())
        .arg("--decode-len")
        .arg(invocation.decode_len.to_string())
        .arg("--max-seq-len")
        .arg(invocation.max_seq_len.to_string())
        .arg("--output-mode")
        .arg(invocation.output_mode)
        .arg("--mode")
        .arg(invocation.modes.join(","))
        .arg("--warmup")
        .arg(invocation.warmup_iters.to_string())
        .arg("--iters")
        .arg(invocation.measure_iters.to_string())
        .arg("--format")
        .arg("json")
        .output()
        .map_err(|error| {
            RuntimeError::new(format!(
                "failed to run {}: {error}",
                invocation.bin.display()
            ))
        })?;
    if !output.status.success() {
        return Err(RuntimeError::new(format!(
            "{} exited with status {}\nstdout:\n{}\nstderr:\n{}",
            invocation.bin.display(),
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ))
        .into());
    }

    let stdout = String::from_utf8(output.stdout).map_err(|error| {
        RuntimeError::new(format!(
            "{} emitted non-UTF8 stdout: {error}",
            invocation.bin.display()
        ))
    })?;
    stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(MixedSessionBenchResultRecord::from_json_line)
        .collect()
}
