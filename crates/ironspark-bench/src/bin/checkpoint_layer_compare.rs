use std::collections::BTreeMap;
use std::env;
use std::path::Path;
use std::process::Command;

use ironspark_bench::{
    checkpoint_layer_compare_usage, compare_layer_records, BenchOutputFormat,
    CheckpointLayerCompareOptions, LayerBenchResultRecord, OperatorCompareOrder,
};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", checkpoint_layer_compare_usage());
        return Ok(());
    }
    let options = CheckpointLayerCompareOptions::parse(args)?;
    for &layer in options.layers() {
        for &seq_len in options.seq_lens() {
            for (metal, mlxcpp) in run_checkpoint_layer_bench_pair(&options, layer, seq_len)? {
                let row = compare_layer_records(&metal, &mlxcpp)?;
                match options.output_format() {
                    BenchOutputFormat::Line => println!("{}", row.to_line()),
                    BenchOutputFormat::Json => println!("{}", row.to_json_line()?),
                }
            }
        }
    }
    Ok(())
}

fn run_checkpoint_layer_bench_pair(
    options: &CheckpointLayerCompareOptions,
    layer: usize,
    seq_len: usize,
) -> Result<Vec<(LayerBenchResultRecord, LayerBenchResultRecord)>> {
    let mut metal_records = BTreeMap::<String, Vec<LayerBenchResultRecord>>::new();
    let mut mlxcpp_records = BTreeMap::<String, Vec<LayerBenchResultRecord>>::new();

    for repeat in 0..options.repeats() {
        let metal_first = match options.order() {
            OperatorCompareOrder::MetalFirst => true,
            OperatorCompareOrder::MlxcppFirst => false,
            OperatorCompareOrder::Balanced => repeat.is_multiple_of(2),
        };
        if metal_first {
            push_records(
                &mut metal_records,
                run_checkpoint_layer_bench(
                    options.metal_bin(),
                    options.model_dir(),
                    options.suite().as_str(),
                    layer,
                    seq_len,
                    options.warmup_iters(),
                    options.measure_iters(),
                )?,
            );
            push_records(
                &mut mlxcpp_records,
                run_checkpoint_layer_bench(
                    options.mlxcpp_bin(),
                    options.model_dir(),
                    options.suite().as_str(),
                    layer,
                    seq_len,
                    options.warmup_iters(),
                    options.measure_iters(),
                )?,
            );
        } else {
            push_records(
                &mut mlxcpp_records,
                run_checkpoint_layer_bench(
                    options.mlxcpp_bin(),
                    options.model_dir(),
                    options.suite().as_str(),
                    layer,
                    seq_len,
                    options.warmup_iters(),
                    options.measure_iters(),
                )?,
            );
            push_records(
                &mut metal_records,
                run_checkpoint_layer_bench(
                    options.metal_bin(),
                    options.model_dir(),
                    options.suite().as_str(),
                    layer,
                    seq_len,
                    options.warmup_iters(),
                    options.measure_iters(),
                )?,
            );
        }
    }

    let mut pairs = Vec::new();
    for (op, metal) in metal_records {
        let mlxcpp = mlxcpp_records.remove(&op).ok_or_else(|| {
            RuntimeError::new(format!("MLX C++ layer bench did not emit op {op}"))
        })?;
        pairs.push((median_p50_record(metal), median_p50_record(mlxcpp)));
    }
    if !mlxcpp_records.is_empty() {
        let extra = mlxcpp_records.keys().cloned().collect::<Vec<_>>().join(",");
        return Err(RuntimeError::new(format!(
            "MLX C++ layer bench emitted unmatched ops: {extra}"
        ))
        .into());
    }
    Ok(pairs)
}

fn push_records(
    records_by_op: &mut BTreeMap<String, Vec<LayerBenchResultRecord>>,
    records: Vec<LayerBenchResultRecord>,
) {
    for record in records {
        records_by_op
            .entry(record.op().to_string())
            .or_default()
            .push(record);
    }
}

fn median_p50_record(mut records: Vec<LayerBenchResultRecord>) -> LayerBenchResultRecord {
    records.sort_by(|left, right| left.latency_us().p50.total_cmp(&right.latency_us().p50));
    records[records.len() / 2].clone()
}

fn run_checkpoint_layer_bench(
    bin: &Path,
    model_dir: &Path,
    suite: &str,
    layer: usize,
    seq_len: usize,
    warmup_iters: usize,
    measure_iters: usize,
) -> Result<Vec<LayerBenchResultRecord>> {
    let output = Command::new(bin)
        .arg("--model-dir")
        .arg(model_dir)
        .arg("--suite")
        .arg(suite)
        .arg("--layer")
        .arg(layer.to_string())
        .arg("--seq-len")
        .arg(seq_len.to_string())
        .arg("--warmup")
        .arg(warmup_iters.to_string())
        .arg("--iters")
        .arg(measure_iters.to_string())
        .arg("--format")
        .arg("json")
        .output()
        .map_err(|error| {
            RuntimeError::new(format!(
                "failed to run checkpoint layer bench {}: {error}",
                bin.display()
            ))
        })?;

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(RuntimeError::new(format!(
            "checkpoint layer bench {} failed with status {}: stdout={stdout:?} stderr={stderr:?}",
            bin.display(),
            output.status
        ))
        .into());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let records = stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(LayerBenchResultRecord::from_json_line)
        .collect::<Result<Vec<_>>>()?;
    if records.is_empty() {
        return Err(RuntimeError::new(format!(
            "checkpoint layer bench {} printed no JSON records",
            bin.display()
        ))
        .into());
    }
    Ok(records)
}
