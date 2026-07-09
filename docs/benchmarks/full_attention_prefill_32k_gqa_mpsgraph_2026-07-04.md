# 32K Full-Attention Prefill GQA MPSGraph Optimization

Date: 2026-07-04

## Summary

This change optimizes the f16 MPSGraph SDPA path used by Qwen full-attention prefill.

The previous MPSGraph graph explicitly tiled K/V heads from `num_kv_heads=4` to `num_heads=16` before SDPA. The optimized graph reshapes Q to `[kv_head, repeat, seq, head_dim]`, reshapes K/V to `[kv_head, 1, seq, head_dim]`, and lets MPSGraph broadcast the head dimension. This keeps the path GQA-aware without switching to the native Metal attention kernel yet.

## Full-Attention Profile

Command:

```bash
target/release/examples/session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --bench-suite full-prefill-profile \
  --seq-len 32768 \
  --decode-len 1 \
  --max-seq-len 32769 \
  --warmup-iters 1 \
  --measure-iters 1
```

Before the GQA-aware MPSGraph layout:

| Scope | Time |
| --- | ---: |
| Profile wall | `5.926 s` |
| Full-attention stage total | `1.994 s` |
| `causal_attention` | `1.659 s` |

After the GQA-aware MPSGraph layout:

| Scope | Time |
| --- | ---: |
| Profile wall | `5.699 s` |
| Full-attention stage total | `1.750 s` |
| `causal_attention` | `1.409 s` |

The main improvement is in SDPA itself: `causal_attention` improves by about `15.1%`, and the full-attention profiled stage total improves by about `12.2%`.

## Session Results

32K full mixed-session prefill:

```bash
target/release/checkpoint_mixed_session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --layer-count 32 \
  --seq-len 32768 \
  --decode-len 1 \
  --max-seq-len 32769 \
  --output-mode hidden \
  --mode session_batched_prefill \
  --warmup 0 \
  --iters 1 \
  --format line
```

| Case | Time | Notes |
| --- | ---: | --- |
| Previous 32K standalone session baseline | `48.365 s` | From `session_32k_nax_compare_2026-06-30.md` |
| Previous 32K layer-family matrix run | `54.452 s` | Long sequential matrix run; more thermal/runtime-state variance |
| Optimized 32K session | `47.077 s` | `allocation_total_bytes=4.501 GiB` |

8K sanity:

| Case | Time |
| --- | ---: |
| Previous 8K session baseline | `7.204 s` |
| Optimized 8K session | `6.904 s` |

## Interpretation

- The optimization does improve the complete session path, but the total 32K gain is modest because full-attention is only 8 of the 32 layers and the remaining wall time is still dominated by linear-attention family work plus low-memory prefill overhead.
- The full-attention profiler now shows the remaining full-attention bottleneck is still SDPA. After this MPSGraph-side improvement, the next larger full-attention opportunity is a native GQA-aware Metal attention kernel.
- Single-run `checkpoint_full_attention_layer_bench` measurements are noisy for MPSGraph because graph creation, cache state, and thermal state move the result noticeably. The session and profile numbers above are the primary evidence for this change.
