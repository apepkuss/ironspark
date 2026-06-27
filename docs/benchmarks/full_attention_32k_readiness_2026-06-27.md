# Full-Attention 32K Readiness - 2026-06-27

## 结论

32K full-attention prefill 在当前 Metal 路径上已经可测，不需要立即切换到新的 streaming/tiled prefill kernel。

关键判断：

- 32K full-attention layer 级 Metal vs MLX C++ NAX 对比可以完成。
- 32K layer residual: Metal `1988.166 ms`, MLX C++ NAX `2619.744 ms`, Metal `1.318x`。
- 32K layer block: Metal `2099.286 ms`, MLX C++ NAX `2817.882 ms`, Metal `1.342x`。
- 32K Metal-only mixed-session prefill 可以完成，p50 `83010.240 ms`。
- 32K MLX C++ NAX mixed-session prefill 失败，错误为 `[metal::malloc] Resource limit (499000) exceeded`。

因此，当前阶段的生产优化目标已经达成：32K full-attention prefill 至少在 layer 级可测，并且 Metal layer 级性能优于 MLX C++ NAX。完整 session 级无法给出 Metal vs MLX speedup，因为 MLX C++ NAX 对比端先触发资源限制。

## 评估口径

- Branch: `perf/full-attention-prefill-32k`
- Base commit: `807c2dc perf(attention): extend full-attention prefill beyond 4k`
- Model: `/Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit`
- Metal layer binary: `target/release/checkpoint_layer_compare`
- MLX C++ NAX layer binary: `target/mlxcpp_operator_bench/mlxcpp_full_attention_layer_bench`
- Metal session binary: `target/release/checkpoint_mixed_session_bench`
- MLX C++ NAX session binary: `target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench`
- Layer: `3`
- Layer count: `32`
- Output mode: `hidden`
- Decode length: `1`
- `max_seq_len`: `seq_len + 1`

## Layer Results

These rows use `--warmup 1 --iters 3`.

| seq_len | op | Metal ms | MLX C++ NAX ms | Metal speedup |
| ---: | --- | ---: | ---: | ---: |
| 32768 | qwen_full_attention_layer | 1988.166 | 2619.744 | 1.318x |
| 32768 | qwen_full_attention_block | 2099.286 | 2817.882 | 1.342x |

Exploratory `--warmup 0 --iters 1` layer rows also completed:

| seq_len | op | Metal ms | MLX C++ NAX ms | Metal speedup |
| ---: | --- | ---: | ---: | ---: |
| 32768 | qwen_full_attention_layer | 1723.107 | 1873.243 | 1.087x |
| 32768 | qwen_full_attention_block | 1811.120 | 2086.217 | 1.152x |

## Session Results

32K Metal-only mixed-session prefill completed:

| seq_len | mode | backend | p50 ms | status |
| ---: | --- | --- | ---: | --- |
| 32768 | session_batched_prefill | Metal | 83010.240 | completed |
| 32768 | session_batched_prefill | MLX C++ NAX | n/a | failed: `[metal::malloc] Resource limit (499000) exceeded` |

The Metal command elapsed time was `197.572s`, including checkpoint loading and benchmark process overhead. The reported benchmark p50 was `83010.240 ms`.

## Commands

32K stable layer compare:

```bash
target/release/checkpoint_layer_compare \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --mlxcpp-bin target/mlxcpp_operator_bench/mlxcpp_full_attention_layer_bench \
  --suite layer \
  --layer 3 \
  --seq-len 32768 \
  --warmup 1 \
  --iters 3 \
  --repeats 1 \
  --format line \
  --order balanced
```

32K Metal-only session prefill:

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

32K MLX C++ NAX session prefill boundary check:

```bash
target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench \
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

## Next Target

The immediate next production target should not be a streaming/tiled prefill kernel yet. The current MPSGraph f16 path is still viable through 32K for Metal and wins the layer-level comparison.

Recommended next step:

1. Measure 32K decode and prefill+decode Metal-only latency.
2. Identify whether the next bottleneck is session memory footprint, MPSGraph causal mask materialization, or decode cache bandwidth.
3. Defer a true streaming/tiled GQA-aware prefill kernel until 32K+ or higher concurrency shows a Metal-side resource boundary.
