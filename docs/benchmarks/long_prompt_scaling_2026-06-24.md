# Long Prompt Scaling Evaluation - 2026-06-24

## 结论

当前 ironspark Metal 后端还不能支撑长 prompt 场景下对 MLX C++ NAX 的整体性能优势评估。短到中等 prompt 下，Metal decode path 仍有明显潜力，但 full-attention prefill 已经落后于 MLX C++ NAX；到 4096-token prompt 时，Metal decode 还会因为 `kv_len > 4096` 落入 scalar fallback，性能断崖式下降。

这次评估最重要的发现不是 8K 的绝对耗时，而是两个明确瓶颈：

- `session_batched_prefill` 在 128-4096 token 全段落后 MLX C++ NAX，4096 token 时约为 `0.672x`。
- `session_decode` 在 prompt=4095 时仍约为 `1.988x`，但 prompt=4096 时跌到约 `0.027x`，根因是 decode attention 的 optimized kernel 只覆盖 `kv_len <= 4096`。

因此，进入 8K/16K/32K agent 长上下文评估前，应先优化 Metal 的长 KV decode attention 和 full-attention prefill；否则继续扩大 seq_len 只会测到当前 correctness-first/fallback 路径的失败边界，而不是 Metal 后端的真实潜力。

## 评估口径

- Model: `/Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit`
- Metal binary: `target/release/checkpoint_mixed_session_compare`
- MLX C++ NAX binary: `target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench`
- Layer count: `32`
- Output mode: `hidden`
- Decode length: `1`
- `max_seq_len`: `seq_len + decode_len`
- Main scaling runs: `--warmup 0 --iters 1 --repeats 1`
- Decode boundary confirmation: `--warmup 1 --iters 3 --repeats 1`

The mixed session benchmark now supports `--mode MODE[,MODE...]`, so long prompt evaluation can run only the relevant session path instead of always paying for `stateless_prefill`.

The table below is an exploratory scaling snapshot for bottleneck discovery. It should not be treated as a statistically stable regression benchmark because most rows use one measured iteration to keep long-prompt runs practical.

## Scaling Results

| seq_len | max_seq_len | prefill Metal ms | prefill MLX ms | prefill speedup | decode Metal ms | decode MLX ms | decode speedup | prefill+decode Metal ms | prefill+decode MLX ms | prefill+decode speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 129 | 427.792 | 357.324 | 0.835x | 9.544 | 21.604 | 2.264x | 424.110 | 350.789 | 0.827x |
| 256 | 257 | 834.390 | 680.048 | 0.815x | 9.876 | 20.025 | 2.028x | 827.286 | 655.314 | 0.792x |
| 512 | 513 | 1645.520 | 1351.742 | 0.821x | 10.943 | 20.326 | 1.857x | 1640.149 | 1338.266 | 0.816x |
| 1024 | 1025 | 3296.727 | 2733.719 | 0.829x | 12.486 | 50.297 | 4.028x | 3363.895 | 2655.411 | 0.789x |
| 2048 | 2049 | 6770.659 | 5513.069 | 0.814x | 19.101 | 50.872 | 2.663x | 6993.258 | 5414.450 | 0.774x |
| 4096 | 4097 | 16467.156 | 11064.882 | 0.672x | 2178.185 | 60.710 | 0.028x | 18051.106 | 10847.527 | 0.601x |

## Decode Boundary

| seq_len | effective decode kv_len | Metal decode ms | MLX decode ms | speedup | notes |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4095 | 4096 | 29.902 | 59.437 | 1.988x | optimized decode attention path |
| 4096 | 4097 | 2151.985 | 58.078 | 0.027x | scalar fallback path |

Root cause:

- `crates/ironspark-runtime/src/backend/metal/native/smoke.metal` defines `IS_ATTENTION_MAX_CACHED_SCORES = 4096`.
- `crates/ironspark-runtime/src/backend/metal/native/shim.m` dispatches `decodeAttentionF32Pipeline` only when `kv_len <= IS_ATTENTION_MAX_CACHED_SCORES`.
- When `kv_len > 4096`, the runtime dispatches `decodeAttentionF32ScalarPipeline`.
- A prompt of 4096 tokens plus the first decoded token gives `kv_len=4097`, which crosses the threshold.

## 8K Attempt

The 8192-token `session_batched_prefill` compare was started with:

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
  --warmup 0 \
  --iters 1 \
  --repeats 1 \
  --format line \
  --order balanced
```

It produced no result after more than 10 minutes and was interrupted. Because the compare process buffers child benchmark output, this run did not provide a valid partial Metal/MLX latency row. Treat 8K as a current implementation boundary, not as a measured speedup point.

## Next Optimization Targets

1. Replace the `kv_len > 4096` decode attention scalar fallback with a tiled or streaming online-softmax Metal kernel. This is the first blocker for agent-length decode.
2. Optimize full-attention prefill. The current path remains slower than MLX C++ NAX across the measured range and becomes dominant before 8K.
3. Add a long-prompt benchmark mode that can optionally skip checksum or stream child output for exploratory runs. The current checksum-preserving compare is good for correctness, but too expensive for 8K+ exploratory scaling.
