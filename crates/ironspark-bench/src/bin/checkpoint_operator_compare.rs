use std::env;
use std::path::Path;
use std::process::Command;

use ironspark_bench::{
    checkpoint_operator_compare_usage, compare_operator_records, BenchOutputFormat,
    BenchResultRecord, CheckpointOperatorCompareOptions, OperatorCompareOrder,
};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", checkpoint_operator_compare_usage());
        return Ok(());
    }
    let options = CheckpointOperatorCompareOptions::parse(args)?;
    for tensor in options.tensors() {
        for &batch in options.batches() {
            let (metal, mlxcpp) = run_checkpoint_bench_pair(&options, tensor, batch)?;
            let row = compare_operator_records(&metal, &mlxcpp)?;
            match options.output_format() {
                BenchOutputFormat::Line => println!("{}", row.to_line()),
                BenchOutputFormat::Json => println!("{}", row.to_json_line()?),
            }
        }
    }
    Ok(())
}

fn run_checkpoint_bench_pair(
    options: &CheckpointOperatorCompareOptions,
    tensor: &str,
    batch: usize,
) -> Result<(BenchResultRecord, BenchResultRecord)> {
    let mut metal_records = Vec::with_capacity(options.repeats());
    let mut mlxcpp_records = Vec::with_capacity(options.repeats());
    for repeat in 0..options.repeats() {
        let metal_first = match options.order() {
            OperatorCompareOrder::MetalFirst => true,
            OperatorCompareOrder::MlxcppFirst => false,
            OperatorCompareOrder::Balanced => repeat.is_multiple_of(2),
        };
        if metal_first {
            metal_records.push(run_checkpoint_bench(
                options.metal_bin(),
                options.model_dir(),
                tensor,
                batch,
                options.warmup_iters(),
                options.measure_iters(),
            )?);
            mlxcpp_records.push(run_checkpoint_bench(
                options.mlxcpp_bin(),
                options.model_dir(),
                tensor,
                batch,
                options.warmup_iters(),
                options.measure_iters(),
            )?);
        } else {
            mlxcpp_records.push(run_checkpoint_bench(
                options.mlxcpp_bin(),
                options.model_dir(),
                tensor,
                batch,
                options.warmup_iters(),
                options.measure_iters(),
            )?);
            metal_records.push(run_checkpoint_bench(
                options.metal_bin(),
                options.model_dir(),
                tensor,
                batch,
                options.warmup_iters(),
                options.measure_iters(),
            )?);
        }
    }

    Ok((
        median_p50_record(metal_records),
        median_p50_record(mlxcpp_records),
    ))
}

fn median_p50_record(mut records: Vec<BenchResultRecord>) -> BenchResultRecord {
    records.sort_by(|left, right| left.latency_us().p50.total_cmp(&right.latency_us().p50));
    records[records.len() / 2].clone()
}

fn run_checkpoint_bench(
    bin: &Path,
    model_dir: &Path,
    tensor: &str,
    batch: usize,
    warmup_iters: usize,
    measure_iters: usize,
) -> Result<BenchResultRecord> {
    let output = Command::new(bin)
        .arg("--model-dir")
        .arg(model_dir)
        .arg("--tensor")
        .arg(tensor)
        .arg("--batch")
        .arg(batch.to_string())
        .arg("--warmup")
        .arg(warmup_iters.to_string())
        .arg("--iters")
        .arg(measure_iters.to_string())
        .arg("--format")
        .arg("json")
        .output()
        .map_err(|error| {
            RuntimeError::new(format!(
                "failed to run checkpoint bench {}: {error}",
                bin.display()
            ))
        })?;

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(RuntimeError::new(format!(
            "checkpoint bench {} failed with status {}: stdout={stdout:?} stderr={stderr:?}",
            bin.display(),
            output.status
        ))
        .into());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .find(|line| !line.trim().is_empty())
        .ok_or_else(|| {
            RuntimeError::new(format!(
                "checkpoint bench {} printed no JSON",
                bin.display()
            ))
        })?;
    BenchResultRecord::from_json_line(line)
}
