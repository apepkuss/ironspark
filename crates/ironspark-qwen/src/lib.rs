//! Qwen inference prototype for ironspark.
//!
//! This crate will own Qwen config parsing, weight loading, model structure,
//! KV cache semantics, and generation flow. Low-level tensor execution belongs
//! in `ironspark-runtime`.

pub mod chat;
pub mod config;
pub mod engine;
pub mod forward;
pub mod generation;
pub mod generator;
pub mod kv_cache;
pub mod loader;
pub mod model;
pub mod session_bench;
pub mod tokenizer;
