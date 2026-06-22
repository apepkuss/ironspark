//! Qwen session benchmark configuration helpers.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use ironspark_runtime::bench::BenchConfig;
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionBenchOptions {
    model_dir: Option<PathBuf>,
    seq_len: usize,
    decode_len: usize,
    max_seq_len: usize,
    warmup_iters: usize,
    measure_iters: usize,
    linear_layer: usize,
    full_layer: usize,
}

impl Default for SessionBenchOptions {
    fn default() -> Self {
        Self {
            model_dir: None,
            seq_len: 4,
            decode_len: 4,
            max_seq_len: 16,
            warmup_iters: 1,
            measure_iters: 3,
            linear_layer: 0,
            full_layer: 3,
        }
    }
}

impl SessionBenchOptions {
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut options = Self::default();
        let mut args = args.into_iter();
        let _program = args.next();
        while let Some(arg) = args.next() {
            let arg = arg.as_ref().to_string_lossy();
            match arg.as_ref() {
                "--model-dir" => {
                    options.model_dir = Some(PathBuf::from(next_value(&mut args, "--model-dir")?));
                }
                "--seq-len" => {
                    options.seq_len = parse_usize(next_value(&mut args, "--seq-len")?, "seq-len")?;
                }
                "--decode-len" => {
                    options.decode_len =
                        parse_usize(next_value(&mut args, "--decode-len")?, "decode-len")?;
                }
                "--max-seq-len" => {
                    options.max_seq_len =
                        parse_usize(next_value(&mut args, "--max-seq-len")?, "max-seq-len")?;
                }
                "--warmup-iters" => {
                    options.warmup_iters =
                        parse_usize(next_value(&mut args, "--warmup-iters")?, "warmup-iters")?;
                }
                "--measure-iters" => {
                    options.measure_iters =
                        parse_usize(next_value(&mut args, "--measure-iters")?, "measure-iters")?;
                }
                "--linear-layer" => {
                    options.linear_layer =
                        parse_usize(next_value(&mut args, "--linear-layer")?, "linear-layer")?;
                }
                "--full-layer" => {
                    options.full_layer =
                        parse_usize(next_value(&mut args, "--full-layer")?, "full-layer")?;
                }
                "--help" | "-h" => return Err(RuntimeError::new(Self::usage()).into()),
                _ => {
                    return Err(
                        RuntimeError::new(format!("unknown session bench argument {arg}")).into(),
                    );
                }
            }
        }
        options.validate()?;
        Ok(options)
    }

    pub fn usage() -> &'static str {
        "usage: session_bench [--model-dir PATH] [--seq-len N] [--decode-len N] [--max-seq-len N] [--warmup-iters N] [--measure-iters N] [--linear-layer N] [--full-layer N]"
    }

    pub fn bench_config(&self) -> BenchConfig {
        BenchConfig::new(self.warmup_iters, self.measure_iters)
    }

    pub fn shape(&self) -> String {
        format!(
            "seq={} decode={} max_seq={} layers=linear{},full{}",
            self.seq_len, self.decode_len, self.max_seq_len, self.linear_layer, self.full_layer
        )
    }

    pub fn model_dir(&self) -> Option<&Path> {
        self.model_dir.as_deref()
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn decode_len(&self) -> usize {
        self.decode_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn warmup_iters(&self) -> usize {
        self.warmup_iters
    }

    pub fn measure_iters(&self) -> usize {
        self.measure_iters
    }

    pub fn linear_layer(&self) -> usize {
        self.linear_layer
    }

    pub fn full_layer(&self) -> usize {
        self.full_layer
    }

    fn validate(&self) -> Result<()> {
        if self.seq_len == 0 {
            return Err(RuntimeError::new("seq-len must be > 0").into());
        }
        if self.decode_len == 0 {
            return Err(RuntimeError::new("decode-len must be > 0").into());
        }
        if self.measure_iters == 0 {
            return Err(RuntimeError::new("measure-iters must be > 0").into());
        }
        if self.seq_len + self.decode_len > self.max_seq_len {
            return Err(RuntimeError::new(format!(
                "max-seq-len {} must be >= seq-len {} + decode-len {}",
                self.max_seq_len, self.seq_len, self.decode_len
            ))
            .into());
        }
        Ok(())
    }
}

fn next_value<I, S>(args: &mut I, flag: &str) -> Result<String>
where
    I: Iterator<Item = S>,
    S: AsRef<OsStr>,
{
    args.next()
        .map(|value| value.as_ref().to_string_lossy().into_owned())
        .ok_or_else(|| RuntimeError::new(format!("{flag} requires a value")).into())
}

fn parse_usize(value: String, name: &str) -> Result<usize> {
    value.parse::<usize>().map_err(|error| {
        RuntimeError::new(format!("failed to parse {name} value {value}: {error}")).into()
    })
}
