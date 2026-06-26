# Long Prompt Prefill Optimization - 2026-06-26

## 结论

`perf/full-attention-prefill-8k` 将 `seq_len > 4096` 的 full-attention prefill 从 scalar fallback 拉回 f16 MPSGraph SDPA 路径。优化前，8K `session_batched_prefill` 在 900 秒内没有完成；优化后，8K 完整 mixed-session prefill 可稳定完成，并且 Metal 快于 MLX C++ NAX。

关键结果：

- 8K session prefill: Metal `17717.649 ms`, MLX C++ NAX `23193.457 ms`, Metal `1.309x`。
- 8K session prefill+decode: Metal `17956.881 ms`, MLX C++ NAX `22644.534 ms`, Metal `1.261x`。
- 16K full-attention layer residual: Metal `387.292 ms`, MLX C++ NAX `506.739 ms`, Metal `1.308x`。
- 16K Metal-only session prefill can complete in `37425.111 ms`; MLX C++ NAX session compare failed with `metal::malloc Resource limit (499000) exceeded`.

This fixes the previous 8K full-attention prefill evaluation boundary. The next unknown boundary is 32K, which was not attempted in this run because it may require a much larger SDPA mask/materialization budget.

## Root Cause

Before this change, the runtime had two separate limits that forced long prefill into slow paths:

- `full_attention_q4_residual_into` used f16 attention only for `64..=4096`.
- `is_metal_command_batch_encode_causal_attention_f16_f32` rejected `seq_len > IS_ATTENTION_MAX_CACHED_SCORES`.

For Qwen3.5 full-attention layers, that meant 8K prefill fell back to correctness-first f32 scalar attention. The scalar path is correct, but too slow for agent-length prompt evaluation.

The optimization removes the artificial f16 SDPA sequence limit and lets full-attention prefill use f16 attention for `seq_len >= 64`.

## Evaluation Setup

- Branch: `perf/full-attention-prefill-8k`
- Baseline branch: `dev`
- Baseline commit: `3a16079 perf(attention): optimize full-attention mpsgraph f16 path`
- Model: `/Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit`
- Metal session binary: `target/release/checkpoint_mixed_session_compare`
- MLX C++ NAX session binary: `target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench`
- Metal layer binary: `target/release/checkpoint_layer_compare`
- MLX C++ NAX layer binary: `target/mlxcpp_operator_bench/mlxcpp_full_attention_layer_bench`
- Layer count: `32`
- Layer plan: 3 linear layers followed by 1 full-attention layer, repeated 8 times
- Output mode: `hidden`
- Decode length: `1`
- `max_seq_len`: `seq_len + decode_len`

The 8K session prefill row below uses `--warmup 1 --iters 3`. The other session rows use exploratory `--warmup 0 --iters 1`, because they are only used to confirm the path is now measurable.

## Session Results

| seq_len | mode | Metal ms | MLX C++ NAX ms | Metal speedup | notes |
| ---: | --- | ---: | ---: | ---: | --- |
| 8192 | session_batched_prefill | 17717.649 | 23193.457 | 1.309x | stable, warmup=1, iters=3 |
| 8192 | session_decode | 44.150 | 97.296 | 2.204x | exploratory, warmup=0, iters=1 |
| 8192 | session_prefill_decode | 17956.881 | 22644.534 | 1.261x | exploratory, warmup=0, iters=1 |
| 16384 | session_batched_prefill | 37425.111 | n/a | n/a | Metal-only completed; MLX C++ NAX compare failed with resource limit |

## Layer Results

These rows use `--warmup 1 --iters 3`.

| seq_len | op | Metal ms | MLX C++ NAX ms | Metal speedup |
| ---: | --- | ---: | ---: | ---: |
| 8192 | qwen_full_attention_layer | 97.114 | 101.519 | 1.045x |
| 8192 | qwen_full_attention_block | 119.284 | 139.431 | 1.169x |
| 16384 | qwen_full_attention_layer | 387.292 | 506.739 | 1.308x |
| 16384 | qwen_full_attention_block | 430.148 | 586.396 | 1.363x |

## Baseline Before Optimization

Before the change, the same 8K `session_batched_prefill` compare did not finish:

```text
seq=8192 mode=session_batched_prefill
TIMEOUT after 900.041s
```

That timeout was collected on `dev` at commit `3a16079`.

## Commands

8K stable session prefill:

```bash
target/release/checkpoint_mixed_session_compare \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --mlxcpp-bin target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench \
  --layer-count 32 \
  --seq-len 8192 \
  --decode-len 1 \
  --max-seq-len 8193 \
  --output-mode hidden \
  --mode session_batched_prefill \
  --warmup 1 \
  --iters 3 \
  --repeats 1 \
  --format line \
  --order balanced
```

8K/16K layer checks:

```bash
target/release/checkpoint_layer_compare \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --mlxcpp-bin target/mlxcpp_operator_bench/mlxcpp_full_attention_layer_bench \
  --suite layer \
  --layer 3 \
  --seq-len <8192|16384> \
  --warmup 1 \
  --iters 3 \
  --repeats 1 \
  --format line \
  --order balanced
```

16K Metal-only session prefill:

```bash
target/release/checkpoint_mixed_session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --layer-count 32 \
  --seq-len 16384 \
  --decode-len 1 \
  --max-seq-len 16385 \
  --output-mode hidden \
  --mode session_batched_prefill \
  --warmup 0 \
  --iters 1 \
  --format line
```

## Next Target

The next production optimization should investigate 32K readiness. The current f16 MPSGraph path still constructs a causal mask of shape `[1, 1, seq_len, seq_len]` and expands GQA K/V heads through MPSGraph tile. That is acceptable at 8K and still workable at 16K for Metal, but 32K may need a true streaming or block-sparse causal attention prefill kernel to avoid quadratic mask materialization.
