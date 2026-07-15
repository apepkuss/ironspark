# Native GQA F16 Attention Kernel Experiment

Date: 2026-07-10

## Summary

This branch adds an explicit native Metal f16 GQA causal attention path for evaluation only. The production full-attention prefill path remains the MPSGraph f16 SDPA implementation.

The native kernel avoids explicit K/V head repeat by selecting `kv_head = head * num_kv_heads / num_heads` inside the kernel. Correctness is covered against the existing MPSGraph f16 GQA path.

## Correctness

Command:

```bash
cargo test -p ironspark-runtime --test tensor_ops causal_attention_f16_native_from_f32_tracks_mpsgraph_gqa_attention
```

Result: passed.

The test compares native f16-input GQA attention with the existing MPSGraph f16 path on `seq_len=32`, `num_heads=4`, `num_kv_heads=2`, `head_dim=64`, tolerance `2.0e-3`.

## Operator Benchmarks

Commands:

```bash
target/release/metal_dense_operator_bench --op causal-attention-f16 --seq-len 128 --warmup 1 --iters 3 --format line
target/release/metal_dense_operator_bench --op causal-attention-f16-native --seq-len 128 --warmup 1 --iters 3 --format line
target/release/metal_dense_operator_bench --op causal-attention-f16 --seq-len 512 --warmup 1 --iters 3 --format line
target/release/metal_dense_operator_bench --op causal-attention-f16-native --seq-len 512 --warmup 1 --iters 3 --format line
target/release/metal_dense_operator_bench --op causal-attention-f16 --seq-len 2048 --warmup 1 --iters 2 --format line
target/release/metal_dense_operator_bench --op causal-attention-f16-native --seq-len 2048 --warmup 1 --iters 2 --format line
target/release/metal_dense_operator_bench --op causal-attention-f16 --seq-len 4096 --warmup 1 --iters 1 --format line
target/release/metal_dense_operator_bench --op causal-attention-f16-native --seq-len 4096 --warmup 1 --iters 1 --format line
target/release/metal_dense_operator_bench --op causal-attention-f16 --seq-len 8192 --warmup 1 --iters 1 --format line
target/release/metal_dense_operator_bench --op causal-attention-f16-native --seq-len 8192 --warmup 1 --iters 1 --format line
```

| seq_len | MPSGraph f16 p50/us | Native f16 p50/us | Native vs MPSGraph |
| ---: | ---: | ---: | ---: |
| 128 | `392.625` | `362.833` | `0.92x` |
| 512 | `1068.750` | `2919.041` | `2.73x` |
| 2048 | `3148.708` | `39877.000` | `12.66x` |
| 4096 | `41029.333` | `158838.542` | `3.87x` |
| 8192 | `97504.667` | `633559.125` | `6.50x` |

Notes:

- The `4096` and `8192` rows use single measured iterations, so they are decision samples rather than stable distributions.
- The native benchmark pre-converts Q/K/V to f16, matching the MPSGraph f16 operator benchmark boundary and measuring attention dispatch only.

## Interpretation

The correctness-first native kernel is useful as a baseline, but it is not a production replacement for MPSGraph SDPA.

Root cause: the current native kernel is a qtile4 scalar-dot implementation, not a FlashAttention-style tiled matrix kernel. It uses `Q_TILE=4`, `K_TILE=16`, repeated per-query-block K/V scans, scalar f16-to-f32 dot products, online softmax, and frequent threadgroup barriers. This wins only at tiny sequence lengths where MPSGraph overhead dominates. Once sequence length reaches long-prompt territory, MPSGraph's fused SDPA remains materially faster.

The next viable native-kernel direction is a different kernel family: larger Q/K tiles, shared K/V staging, and SIMD-group matrix multiply accumulation. Small edits to the current qtile4 kernel are unlikely to close the gap.
