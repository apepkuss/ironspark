# Full-Attention Flash GQA Kernel Design

## Goal

Implement a native Metal causal GQA prefill kernel for the Qwen 3.5 full-attention shape (`num_heads=16`, `num_kv_heads=4`, `head_dim=256`) that uses tiled SIMD-group matrix multiplication and beats the current MPSGraph f16 SDPA path at long sequence lengths.

## Scope

- Accept device-resident f16 Q/K/V in the existing sequence-major layouts.
- Produce f32 context in the existing `[seq_len * num_heads, head_dim]` layout.
- Map each query head directly to its KV head; do not materialize repeated K/V heads.
- Apply causal masking from absolute query/key positions.
- Use online softmax so no `seq_len x seq_len` score tensor is allocated.
- Optimize prefill only. Decode attention remains unchanged.
- Support `head_dim=256` only in the first production candidate. Unsupported shapes return an error instead of silently falling back.

## Kernel Architecture

The kernel processes one query-head tile per threadgroup. Q and the current K tile are staged as f16 values, `QK^T` is computed with 8x8 SIMD-group MMA fragments, and scores are scaled and causally masked. Per-query online maximum and denominator state rescale the accumulated output between K tiles. The probability tile is then multiplied by V with SIMD-group MMA.

Tile sizes are compile-time constants. The first search matrix is `Q={8,16}` and `K={32,64}`. Variants that exceed threadgroup memory or cause excessive register spilling are discarded before latency comparison.

## Integration Boundary

The runtime exposes a separate Flash dispatch while it is under evaluation. The benchmark compares it with `encode_causal_attention_f16_f32` using the same pre-converted f16 Q/K/V buffers and the same f32 output boundary. Production full-attention prefill switches to the Flash dispatch only after the operator gate passes.

The completed branch is squash-merged to `dev` only if the production path is correct and the long-sequence performance gate passes. The existing qtile4 kernel remains an explicit baseline and is not selected by the session path.

## Correctness

- Compare against the current MPSGraph f16 GQA path.
- Cover Qwen's real `head_dim=256`, `16:4` GQA ratio, a partial Q tile, and a partial K tile.
- Require elementwise absolute error at most `3e-3` for deterministic patterned inputs.
- Validate and reject non-256 head dimensions in the Flash API.

## Performance Gate

- Operator matrix: `seq_len=512, 2048, 4096, 8192`, with identical warmup and measured iteration counts for MPSGraph and Flash.
- Required: Flash p50 lower than MPSGraph at `2048`, `4096`, and `8192`.
- Required: no non-finite output and no quadratic score allocation at `16384` and `32768`.
- After operator success, rerun the 32K full-attention profiler and mixed-session benchmark.
- Final cross-backend measurements use the updated `/Users/xin/.local/mlx` environment for MLX C++ NAX.

## Verification

Run targeted correctness tests during TDD, then the complete workspace validation required by the repository workflow: `cargo fmt`, nightly format check, nightly Clippy with warnings denied, and release build. Record benchmark commands and raw p50 results in `docs/benchmarks`.
