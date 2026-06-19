//! Runtime boundary for the ironspark prototype.
//!
//! This crate owns low-level execution concepts such as tensors, buffers,
//! command submission, kernels, and accelerator backends. It intentionally does
//! not know about Qwen model structure, tokenization, prompts, or generation.

pub mod backend;
pub mod bench;
pub mod buffer;
pub mod command;
pub mod dtype;
pub mod error;
pub mod kernel;
pub mod quant;
pub mod tensor;

pub use error::{Error, Result};
