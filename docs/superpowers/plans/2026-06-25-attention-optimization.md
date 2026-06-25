# Attention Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expand Qwen3.5 4K full-attention residual Metal performance beyond MLX C++ NAX by first reducing MPSGraph SDPA peripheral overhead, then implementing a Qwen-specialized GQA-aware Metal attention kernel if needed.

**Architecture:** Keep the existing session/full-attention runtime APIs stable. Optimize the current f16 MPSGraph SDPA path by reducing conversion and layout overhead before adding a separate native GQA prefill kernel guarded by correctness and benchmark evidence.

**Tech Stack:** Rust workspace, Objective-C Metal shim, Metal kernels, MPSGraph SDPA, Qwen3.5 MLX 4-bit checkpoint benches.

## Global Constraints

- Answer and report in Chinese to Boss.
- Do not add compatibility code unless Boss requests it.
- Use root-cause performance evidence before changing kernels.
- Rust changes require `cargo fmt`, `cargo +nightly fmt --all -- --check`, `cargo +nightly clippy --all-features --workspace -- -D warnings`, and `cargo build --release`.
- Target validation model: `/Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit`.
- MLX C++ comparison must use NAX-enabled bench binaries under `target/mlxcpp_operator_bench`.

---

### Task 1: Measure Current Attention Cost

**Files:**
- Read: `crates/ironspark-bench/src/bin/checkpoint_full_attention_layer_bench.rs`
- Read: `crates/ironspark-runtime/src/backend/metal/mod.rs`
- Read: `crates/ironspark-runtime/src/backend/metal/native/shim.m`

**Interfaces:**
- Consumes: `checkpoint_layer_compare`, `checkpoint_full_attention_layer_bench`, `checkpoint_mixed_session_compare`.
- Produces: A concrete bottleneck decision for Task 2.

- [ ] Run 4K residual/layer compare against MLX C++ NAX.
- [ ] Run 4K prefill-op breakdown and identify f32->f16 conversion, MPSGraph SDPA, and residual total cost.
- [ ] Decide whether MPSGraph peripheral changes can plausibly produce a larger residual margin.

### Task 2: Add Correctness Coverage For Optimized SDPA Inputs

**Files:**
- Modify: `crates/ironspark-runtime/tests/tensor_ops.rs`
- Modify: `crates/ironspark-runtime/tests/full_attention_q4.rs`

**Interfaces:**
- Consumes: existing `causal_attention_f32` and full-attention scratch APIs.
- Produces: Tests that fail until optimized f16/layout path is implemented or exposed.

- [ ] Add a test comparing the optimized f16 SDPA input path against f32 causal attention within an explicit tolerance.
- [ ] Add a full-attention scratch test that exercises the optimized residual path at `seq_len >= 64`.
- [ ] Run targeted tests and confirm the new coverage fails for missing API or path before implementation.

### Task 3: Reduce MPSGraph Peripheral Overhead

**Files:**
- Modify: `crates/ironspark-runtime/src/backend/metal/native/smoke.metal`
- Modify: `crates/ironspark-runtime/src/backend/metal/native/shim.h`
- Modify: `crates/ironspark-runtime/src/backend/metal/native/shim.m`
- Modify: `crates/ironspark-runtime/src/backend/metal/sys.rs`
- Modify: `crates/ironspark-runtime/src/backend/metal/command.rs`
- Modify: `crates/ironspark-runtime/src/backend/metal/mod.rs`

**Interfaces:**
- Consumes: `QkRmsNormRopeF32Dispatch`, `CausalAttentionF32Dispatch`, full-attention scratch buffers.
- Produces: A path that reduces or removes separate Q/K/V f32->f16 conversion and/or MPSGraph layout/tile overhead.

- [ ] Implement the smallest native API that removes measured overhead without changing public model/session behavior.
- [ ] Route only the validated full-attention scratch hot path through it.
- [ ] Run correctness tests and 4K residual/session benches.

### Task 4: Implement GQA-Aware Kernel If MPSGraph Is Insufficient

**Files:**
- Modify: `crates/ironspark-runtime/src/backend/metal/native/smoke.metal`
- Modify: `crates/ironspark-runtime/src/backend/metal/native/shim.h`
- Modify: `crates/ironspark-runtime/src/backend/metal/native/shim.m`
- Modify: `crates/ironspark-runtime/src/backend/metal/sys.rs`
- Modify: `crates/ironspark-runtime/src/backend/metal/command.rs`
- Modify: `crates/ironspark-runtime/src/backend/metal/mod.rs`

**Interfaces:**
- Consumes: Qwen full-attention shapes `num_heads=16`, `num_kv_heads=4`, `head_dim=256`, causal prefill.
- Produces: A native Metal attention path that maps query heads to KV heads without K/V repeat.

- [ ] Add correctness-first GQA kernel test against reference attention.
- [ ] Implement tiled causal softmax with direct KV head mapping.
- [ ] Benchmark 4K first, then inspect 8K+ readiness.

### Task 5: Final Verification

**Files:**
- All modified Rust/Metal runtime and bench files.

**Interfaces:**
- Consumes: final implementation from Tasks 2-4.
- Produces: verified performance and correctness summary.

- [ ] Run `cargo fmt`.
- [ ] Run `cargo +nightly fmt --all -- --check`.
- [ ] Run targeted correctness tests.
- [ ] Run `cargo +nightly clippy --all-features --workspace -- -D warnings`.
- [ ] Run `cargo build --release`.
- [ ] Run 4K `checkpoint_layer_compare` and `checkpoint_mixed_session_compare`.
