# Full-Attention Flash GQA Kernel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and integrate a tiled MMA f16 GQA causal prefill kernel for Qwen head dimension 256 that beats MPSGraph f16 SDPA on long sequence lengths.

**Architecture:** Add an evaluation-specific Flash dispatch through the existing Objective-C shim and Rust command API. The Metal kernel uses 8x8 SIMD-group matrix fragments, online softmax, direct GQA head mapping, and bounded threadgroup scratch; production prefill is changed only after the operator benchmark gate passes.

**Tech Stack:** Rust, Objective-C Metal shim, Metal Shading Language, MPSGraph reference path, Cargo tests and benchmark binaries.

## Global Constraints

- The first Flash kernel supports `head_dim=256` only and rejects other dimensions.
- Inputs are f16 device buffers and output is f32.
- No explicit K/V head expansion and no quadratic score buffer.
- Branch and commit names use Conventional Commit prefixes without `codex/`.
- Every Rust change must pass `cargo fmt`, `cargo +nightly fmt --all -- --check`, `cargo +nightly clippy --all-features --workspace -- -D warnings`, and `cargo build --release`.

---

### Task 1: Flash Runtime API And Correctness Contract

**Files:**
- Modify: `crates/ironspark-runtime/tests/tensor_ops.rs`
- Modify: `crates/ironspark-runtime/src/backend/metal/mod.rs`
- Modify: `crates/ironspark-runtime/src/backend/metal/command.rs`
- Modify: `crates/ironspark-runtime/src/backend/metal/sys.rs`
- Modify: `crates/ironspark-runtime/src/backend/metal/native/shim.h`
- Modify: `crates/ironspark-runtime/src/backend/metal/native/shim.m`

**Interfaces:**
- Produces: `MetalRuntime::causal_attention_f16_flash_from_f32(...) -> Result<Tensor>`.
- Produces: `CommandBatch::encode_causal_attention_f16_flash_f32(...) -> Result<&mut Self>`.
- Produces: C ABI `is_metal_command_batch_encode_causal_attention_f16_flash_f32(...)`.

- [ ] **Step 1: Write the failing Qwen-shape correctness test**

Add a test using `seq_len=35`, `num_heads=16`, `num_kv_heads=4`, and `head_dim=256`. Build patterned Q/K/V tensors, evaluate MPSGraph with `causal_attention_f16_from_f32`, call the missing `causal_attention_f16_flash_from_f32`, and compare with tolerance `3.0e-3`.

- [ ] **Step 2: Run the test and verify RED**

Run: `cargo test -p ironspark-runtime --test tensor_ops causal_attention_f16_flash_from_f32_tracks_mpsgraph_qwen_shape`

Expected: compile failure because `causal_attention_f16_flash_from_f32` is not defined.

- [ ] **Step 3: Add the Rust and C ABI plumbing**

Mirror the native evaluation path with Flash-specific names. Validate Q/K/V shapes through `validate_causal_attention_inputs`, allocate f16 conversion buffers in the runtime helper, and require `head_dim == 256` in the shim before encoding.

- [ ] **Step 4: Keep the test RED at the kernel boundary**

Run the targeted test again.

Expected: runtime creation or dispatch fails because the Flash pipeline/kernel is not defined.

### Task 2: Tiled MMA Kernel

**Files:**
- Modify: `crates/ironspark-runtime/src/backend/metal/native/smoke.metal`
- Modify: `crates/ironspark-runtime/src/backend/metal/native/shim.m`

**Interfaces:**
- Produces: host-visible kernel `is_causal_attention_f16_gqa_flash_d256`.
- Consumes: sequence-major f16 Q/K/V, f32 output, and `seq_len/num_heads/num_kv_heads/head_dim` constants.

- [ ] **Step 1: Add a minimal d256 MMA kernel**

Include `<metal_simdgroup>` and `<metal_simdgroup_matrix>`. Use 8x8 matrix fragments for `QK^T` and probability-by-V, direct `kv_head = head * num_kv_heads / num_heads`, causal masking, and online softmax state.

- [ ] **Step 2: Register the pipeline and bounded threadgroup memory**

Create the Flash pipeline during runtime initialization. Encode one threadgroup per query tile and query head with a fixed SIMD-group count and explicit dynamic threadgroup memory length derived from the selected tile shape.

- [ ] **Step 3: Run the targeted test and verify GREEN**

Run: `cargo test -p ironspark-runtime --test tensor_ops causal_attention_f16_flash_from_f32_tracks_mpsgraph_qwen_shape`

Expected: one test passes with no Metal validation error.

- [ ] **Step 4: Add rejection coverage**

Add a test that calls the Flash API with `head_dim=64` and asserts that the error contains `head_dim 256`. Run it first before adding any missing Rust-side validation, then make it pass.

### Task 3: Operator Benchmark And Tile Selection

**Files:**
- Modify: `crates/ironspark-bench/tests/operator_bench.rs`
- Modify: `crates/ironspark-bench/src/lib.rs`
- Modify: `crates/ironspark-bench/src/bin/metal_dense_operator_bench.rs`
- Modify: `crates/ironspark-runtime/src/backend/metal/native/smoke.metal`
- Modify: `crates/ironspark-runtime/src/backend/metal/native/shim.m`

**Interfaces:**
- Produces: CLI operation `causal-attention-f16-flash`.

- [ ] **Step 1: Add and verify a failing CLI parser test**

Parse `--op causal-attention-f16-flash`, assert the new enum value and string form, and run `cargo test -p ironspark-bench --test operator_bench dense_operator_bench_options_parse_f16_flash_causal_attention_profile` to observe the missing variant failure.

- [ ] **Step 2: Implement benchmark dispatch**

Pre-convert patterned Q/K/V to f16 once, then time only `encode_causal_attention_f16_flash_f32`, matching the MPSGraph operator boundary.

- [ ] **Step 3: Build release benchmark**

Run: `cargo build --release --bin metal_dense_operator_bench`.

- [ ] **Step 4: Measure the fixed comparison matrix**

Run both `causal-attention-f16` and `causal-attention-f16-flash` at sequence lengths `512`, `2048`, `4096`, and `8192` with equal warmup/iteration settings. Record p50 values and ratios.

- [ ] **Step 5: Tune one variable per benchmark cycle**

Compare tile candidates `Q={8,16}` and `K={32,64}`. Change only tile dimensions or SIMD-group count in each cycle, retain the fastest correct variant, and stop if three distinct architectural attempts fail to beat MPSGraph at `2048-8192`.

### Task 4: Production Prefill Integration

**Files:**
- Modify: `crates/ironspark-runtime/src/backend/metal/mod.rs`
- Modify: `crates/ironspark-runtime/tests/full_attention_q4.rs`
- Modify: `crates/ironspark-qwen/tests/qwen_forward.rs`

**Interfaces:**
- Consumes: `CommandBatch::encode_causal_attention_f16_flash_f32`.
- Produces: Qwen full-attention prefill using Flash for the supported f16 d256 path.

- [ ] **Step 1: Add a production-path regression test**

Extend the full-attention fused test to use a partial tile sequence length and compare the complete block output and cache state with the existing reference path.

- [ ] **Step 2: Verify the test catches dispatch replacement**

Introduce the Flash dispatch selection only for the already-supported f16 prefill path and run the targeted test before any tolerance adjustment.

- [ ] **Step 3: Replace the MPSGraph dispatch**

Use the Flash command in both normal and profiled full-attention prefill paths. Leave decode and f32 paths unchanged.

- [ ] **Step 4: Run targeted runtime and Qwen tests**

Run: `cargo test -p ironspark-runtime --test full_attention_q4` and `cargo test -p ironspark-qwen --test qwen_forward`.

### Task 5: Long-Context Validation And Completion

**Files:**
- Create: `docs/benchmarks/full_attention_flash_gqa_kernel_2026-07-15.md`

**Interfaces:**
- Produces: reproducible correctness, operator, profile, session, and memory evidence.

- [ ] **Step 1: Run 16K and 32K operator smoke measurements**

Verify finite output, successful completion, and bounded allocation behavior.

- [ ] **Step 2: Run 32K full-attention profile and mixed session**

Use the local Qwen3.5-4B-MLX-4bit checkpoint and the existing `full-prefill-profile` and mixed-session commands. Compare with the documented MPSGraph baseline.

- [ ] **Step 3: Write the benchmark report**

Record hardware/runtime boundary, commands, raw p50 values, ratios, correctness tolerance, and whether each gate passed.

- [ ] **Step 4: Run mandatory verification**

Run `cargo fmt`, `cargo +nightly fmt --all -- --check`, `cargo +nightly clippy --all-features --workspace -- -D warnings`, `cargo build --release`, relevant targeted tests, and `git diff --check`.

- [ ] **Step 5: Review and commit**

Review the final diff for unsupported fallback behavior, accidental qtile4 production selection, and benchmark-boundary mismatches. Commit with `perf(attention): add flash gqa prefill kernel` only after fresh verification evidence.
