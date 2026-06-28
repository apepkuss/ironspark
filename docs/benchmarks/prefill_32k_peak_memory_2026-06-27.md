# 32K Prefill Peak Memory Optimization - 2026-06-27

## Summary

The 32K mixed-session prefill peak memory issue is fixed for the Qwen3.5-4B MLX 4-bit checkpoint.

Final path:

- Keep long-context session resident weights q4-only.
- During 32K prefill, upload temporary f16-only fast weights per 4-layer group.
- Reuse one compact linear/full prefill scratch pair across all groups, then release it before returning.
- Mark KV and linear recurrent caches only after the whole prefill succeeds.

This reduces 32K `session_batched_prefill` peak RSS from about `20.13 GiB` to `7.829 GiB`, and reduces Rust-owned session allocation from `37.684 GiB` to `4.501 GiB`.

The final p50 is `93.951 s`, about `1.138x` of the previous fast resident-scratch path's `82.555 s`, while using much less peak memory.

## Final Result

Model:

- `/Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit`
- `layer_count=32`
- `seq_len=32768`
- `decode_len=1`
- `max_seq_len=32769`
- `output_mode=hidden`
- `warmup=0`
- `iters=1`

| Path | p50 | Peak RSS | Session Allocation | Model Weights | Full KV | Linear State | Retained Prefill Scratch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline resident scratch | `82.555 s` | `20.13 GiB` | `37.684 GiB` | `11.377 GiB` | `2.000 GiB` | `0.049 GiB` | `24.258 GiB` |
| q4 resident + f16-only temp-fast grouped scratch | `93.951 s` | `7.829 GiB` | `4.501 GiB` | `2.451 GiB` | `2.000 GiB` | `0.049 GiB` | `0 GiB` |

Observed final benchmark line:

```text
backend=metal-ironspark op=qwen_mixed_session mode=session_batched_prefill shape=seq=32768 decode=1 max_seq=32769 layers=32 plan=linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full output=hidden layer_count=32 layer_plan=linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full seq_len=32768 decode_len=1 max_seq_len=32769 output_mode=hidden warmup=0 iters=1 mean_us=93951216.709 min_us=93951216.709 p50_us=93951216.709 p95_us=93951216.709 max_us=93951216.709 allocation_total_bytes=4832735488 allocation_model_weights_bytes=2631864320 allocation_full_kv_cache_bytes=2147549184 allocation_linear_state_cache_bytes=52690944 allocation_prefill_scratch_bytes=0 allocation_decode_scratch_bytes=631040 output_readback_bytes=335544320
```

`/usr/bin/time -l` reported:

```text
8406056960 maximum resident set size
35827833864 peak memory footprint
```

## Implementation Notes

Long-context sessions now avoid retaining the optional dequantized f16 cache for every q4 affine matrix. The runtime supports q4-only uploads with explicit `has_f16_values()` checks so MPS f16 paths are used only when the cache exists.

For the 32K prefill path, temporary fast weights are uploaded per group instead of being resident for the whole session. These temporary affine matrices are f16-only: they keep the dequantized f16 cache needed by the MPS paths but do not re-upload packed q4 values, scales, or biases. The group size is `4`, matching the Qwen3.5 layer rhythm of three linear-attention layers followed by one full-attention layer.

The compact scratch change removes buffers that are unused on the active fast path:

- Full-attention prefill no longer allocates `mlp_gate` and `mlp_up` fallback tensors when the gate/up concat fast path is available.
- Linear-attention prefill reuses `normed` as the gated-heads buffer.
- Linear-attention prefill reuses `mlp_gate` as the activated SwiGLU buffer.
- The low-memory session path reuses the same compact linear/full scratch pair across all 4-layer groups instead of reallocating it per group.

## Follow-Up

The memory target is met, and the temporary upload/scratch overhead has been reduced enough that 32K `session_batched_prefill` is within about `13.8%` of the previous high-memory fast path. Further gains should come from optimizing the actual 32K linear-attention and full-attention compute paths rather than from more upload/scratch lifecycle work.

## Linear-Attention Projection Concat Follow-Up

The next optimization added concat fast paths for the 32K low-memory linear-attention prefill path:

- qkv/z/a/b input projections are uploaded as one temporary f16 concat matrix per linear layer group.
- The normalized attention input is converted to f16 once, projected once through MPS, then split back into qkv/z/a/b scratch tensors by a native Metal split kernel.
- Linear MLP gate/up projections are uploaded as one temporary f16 concat matrix and split with the existing SiLU gate/up kernel.

Observed 32K `session_batched_prefill` results after the concat change:

| Path | p50 | Peak RSS | Session Allocation | Model Weights | Full KV | Linear State | Retained Prefill Scratch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q4 resident + f16-only temp-fast grouped scratch | `93.951 s` | `7.829 GiB` | `4.501 GiB` | `2.451 GiB` | `2.000 GiB` | `0.049 GiB` | `0 GiB` |
| + linear qkv/z/a/b concat and linear MLP gate/up concat | `91.865 s` | `8.270 GiB` | `4.501 GiB` | `2.451 GiB` | `2.000 GiB` | `0.049 GiB` | `0 GiB` |

Layer-count probes:

| Layers | Plan | Previous p50 | Concat p50 |
| ---: | --- | ---: | ---: |
| 1 | `linear` | `3.303 s` | `3.234 s` |
| 3 | `linear,linear,linear` | `9.528 s` | `9.287 s` |
| 4 | `linear,linear,linear,full` | `11.911 s` | `11.682 s` |

Observed final benchmark line:

```text
backend=metal-ironspark op=qwen_mixed_session mode=session_batched_prefill shape=seq=32768 decode=1 max_seq=32769 layers=32 plan=linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full output=hidden layer_count=32 layer_plan=linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full seq_len=32768 decode_len=1 max_seq_len=32769 output_mode=hidden warmup=0 iters=1 mean_us=91865495.916 min_us=91865495.916 p50_us=91865495.916 p95_us=91865495.916 max_us=91865495.916 allocation_total_bytes=4832735488 allocation_model_weights_bytes=2631864320 allocation_full_kv_cache_bytes=2147549184 allocation_linear_state_cache_bytes=52690944 allocation_prefill_scratch_bytes=0 allocation_decode_scratch_bytes=631040 output_readback_bytes=335544320
```

`/usr/bin/time -l` reported:

```text
8880635904 maximum resident set size
39465180528 peak memory footprint
```

The concat change improves full 32K prefill by about `2.2%`. Peak RSS increases by about `0.44 GiB` because the active linear prefill scratch now includes f16 attention input and concat projection output buffers. This suggests projection launch reduction helps, but the dominant remaining cost is still inside the large MPS projections and gated-delta/attention compute rather than Rust-side orchestration.

## Linear-Attention Gated-Delta Threadgroup Follow-Up

The next staged profile confirmed that the remaining linear-attention prefill bottleneck was the gated-delta recurrence, not the concat projection path. On the first linear-attention layer at `seq_len=32768`, the staged profile before the core optimization was:

| Stage | Mean |
| --- | ---: |
| total | `2724.373 ms` |
| `gated_delta` | `2237.418 ms` |
| `input_projections` | `110.906 ms` |
| `mlp_gate_up` | `116.696 ms` |
| `mlp_down_residual` | `111.584 ms` |

Root cause: the previous `gated_delta_with_state` kernel launched one thread per `(value_head, value_dim)` lane. For Qwen3.5-4B, that is only `32 * 128 = 4096` threads, and each thread serially scanned all `32768` tokens and all `128` key dimensions. Precomputing scalar `decay`/`beta` gates alone did not improve the profile because the recurrence dot/update loops dominated the work.

The optimized path now uses a native Metal threadgroup kernel for the precomputed recurrence:

- One threadgroup per `(value_head, value_dim)` lane.
- `key_head_dim` threads per group.
- Each thread keeps one recurrent state scalar for one key dimension.
- Threadgroup reductions compute `state dot k` and `state dot q` for each token.
- The prefill scratch owns `gate_decay` and `gate_beta` tensors so the production session path and staged profile path use the same implementation.

Observed staged profile after the threadgroup kernel:

| Stage | Mean | Share |
| --- | ---: | ---: |
| total | `947.367 ms` | `100.0%` |
| `gated_delta` | `471.014 ms` | `49.7%` |
| `gated_delta_params` | `0.363 ms` | `0.0%` |
| `input_projections` | `106.235 ms` | `11.2%` |
| `mlp_gate_up` | `119.165 ms` | `12.6%` |
| `mlp_down_residual` | `112.748 ms` | `11.9%` |

32K `session_batched_prefill` probes:

| Layers | Plan | Before gated-delta threadgroup | After gated-delta threadgroup |
| ---: | --- | ---: | ---: |
| 1 | `linear` | `3.234 s` | `1.417 s` |
| 3 | `linear,linear,linear` | `9.287 s` | `4.727 s` |
| 32 | mixed 3 linear + 1 full repeated | `91.865 s` | `49.671 s` |

Observed 32-layer benchmark line after the core optimization:

```text
backend=metal-ironspark op=qwen_mixed_session mode=session_batched_prefill shape=seq=32768 decode=1 max_seq=32769 layers=32 plan=linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full output=hidden layer_count=32 layer_plan=linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full,linear,linear,linear,full seq_len=32768 decode_len=1 max_seq_len=32769 output_mode=hidden warmup=0 iters=1 mean_us=49670993.375 min_us=49670993.375 p50_us=49670993.375 p95_us=49670993.375 max_us=49670993.375 allocation_total_bytes=4832735488 allocation_model_weights_bytes=2631864320 allocation_full_kv_cache_bytes=2147549184 allocation_linear_state_cache_bytes=52690944 allocation_prefill_scratch_bytes=0 allocation_decode_scratch_bytes=631040 output_readback_bytes=335544320
```

The full 32K mixed-session prefill improves by about `1.85x` versus the projection-concat baseline while keeping the same logical session allocation categories. Peak RSS was not resampled in this pass; the benchmark-reported owned Metal buffer totals are unchanged in the important resident categories.
