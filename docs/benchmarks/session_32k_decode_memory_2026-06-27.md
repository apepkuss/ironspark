# 32K Session Decode Memory Diagnostics - 2026-06-27

## 结论

32K mixed-session 的当前主要瓶颈不是单 token decode，而是 prefill latency 和 prefill/session 常驻内存。

关键结果：

- 32K `session_decode` 单 token decode p50 为 `96.676 ms`。
- 32K `session_batched_prefill` p50 为 `82890.047 ms`。
- 32K `session_prefill_decode` p50 为 `83272.836 ms`，基本等同于 prefill。
- 进程 RSS 峰值为 `20.13-20.71 GB`；decode / prefill+decode 相比纯 prefill 只高约 `0.58 GB`。
- 采样期间 `pageouts` 没有增加，因此这次 Metal-only 32K 运行没有观察到系统换页瓶颈。

因此，当前优化优先级应放在 32K prefill 路径和 session prefill scratch 内存，而不是先继续压低单 token decode kernel。

## 评估口径

- Branch: `bench/session-32k-memory-diagnostics`
- Base commit: `8eb85af docs(bench): document 32k prefill readiness`
- Model: `/Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit`
- Binary: `target/release/checkpoint_mixed_session_bench`
- Layer count: `32`
- Layer plan: 3 linear-attention layers followed by 1 full-attention layer, repeated 8 times
- `seq_len`: `32768`
- `decode_len`: `1`
- `max_seq_len`: `32769`
- Output mode: `hidden`
- Warmup: `0`
- Iterations: `1`
- RSS sampling: `ps` every 1 second around the benchmark process
- Raw logs: `/tmp/ironspark_32k_memory_2026-06-27`

## Results

| mode | timed p50 | process elapsed | peak RSS | peak time | final RSS | notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `session_batched_prefill` | `82890.047 ms` | `196.436 s` | `20131.000 MB` | `127.582 s` | `20130.953 MB` | prefill timing plus checksum pass |
| `session_decode` | `96.676 ms` | `198.440 s` | `20711.359 MB` | `129.606 s` | `20711.328 MB` | timed region is decode-only; process still runs prefill to build 32K KV state |
| `session_prefill_decode` | `83272.836 ms` | `197.407 s` | `20703.125 MB` | `128.581 s` | `20703.109 MB` | end-to-end prefill plus one decoded token |

RSS reached most of its final value early:

| mode | RSS near 1s | RSS near 30s | RSS near 90s | RSS near 120s |
| --- | ---: | ---: | ---: | ---: |
| `session_batched_prefill` | `2011 MB` | `20060 MB` | `20060 MB` | `20130 MB` |
| `session_decode` | `1963 MB` | `20060 MB` | `20060 MB` | `20711 MB` |
| `session_prefill_decode` | `1975 MB` | `20060 MB` | `20060 MB` | `20703 MB` |

This points to resident model/session/prefill resources, not a short decode-only transient spike.

## Source-Level Memory Attribution

The Qwen3.5-4B MLX 4-bit config used here has:

- Hidden size: `2560`
- Intermediate size: `9216`
- Layers: `32`
- Full-attention layers: `8`
- Full-attention heads: `16`
- Full-attention KV heads: `4`
- Head dim: `256`
- Linear-attention key heads: `16`
- Linear-attention value heads: `32`
- Linear-attention key/value head dim: `128`

The session path allocates these important resident resources:

- `QwenMlxMetalSession::new` uploads model weights and allocates layer caches.
- `create_session_layer_caches` allocates f32 KV cache for each full-attention layer.
- `create_session_prefill_scratch` allocates shared 32K prefill scratch for full-attention and linear-attention layers.
- The first batched prefill keeps the prefill scratch alive on the session for reuse.
- `session_decode` timing excludes prefill, but its process memory includes the already built 32K KV cache and scratch allocation.

Estimated owned buffer sizes from tensor shapes:

| resource | estimate | why it matters |
| --- | ---: | --- |
| full-attention f32 KV cache | `2.000 GiB` | `8 layers * K/V * 32769 * 4 KV heads * 256 dim * f32` |
| shared full-attention prefill scratch | `13.500 GiB` | includes large qkv, q/gate/context, MLP, and f16 conversion buffers |
| shared linear-attention prefill scratch | `10.133 GiB` | includes qkv/conv, recurrent scan intermediates, and MLP buffers |
| prefill hidden ping-pong buffers | `0.625 GiB` | two `[32768, 2560]` f32 buffers |

The static owned-buffer estimate is larger than measured RSS because Metal virtual allocations and actual resident pages are not identical on macOS unified memory. Still, the breakdown explains why RSS climbs to about `20 GB` before the timed prefill completes.

Largest individual scratch allocations:

| path | buffer | estimate |
| --- | --- | ---: |
| full-attention prefill | `mlp_gate_up` | `2304 MiB` |
| full-attention prefill | `qkv_concat` | `1280 MiB` |
| full-attention prefill | `q_and_gate` | `1024 MiB` |
| full-attention prefill | `mlp_gate`, `mlp_up`, `mlp_activated` | `1152 MiB` each |
| linear-attention prefill | `qkv`, `conv_out` | `1024 MiB` each |
| linear-attention prefill | `mlp_gate`, `mlp_up`, `mlp_activated` | `1152 MiB` each |
| linear-attention prefill | `z`, `v`, `y`, `normed`, `gated_heads` | `512 MiB` each |

MPSGraph internal SDPA resources, including causal mask / reshape / tile materialization, are not directly counted in the Rust-owned scratch estimate. They remain a likely scaling risk for 64K+ prefill, but this 32K run shows the immediate memory pressure is already dominated by resident session scratch and cache design.

## Commands

Each mode was run in a separate process with RSS sampling.

```bash
target/release/checkpoint_mixed_session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --layer-count 32 \
  --seq-len 32768 \
  --decode-len 1 \
  --max-seq-len 32769 \
  --output-mode hidden \
  --warmup 0 \
  --iters 1 \
  --format line \
  --mode session_batched_prefill
```

```bash
target/release/checkpoint_mixed_session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --layer-count 32 \
  --seq-len 32768 \
  --decode-len 1 \
  --max-seq-len 32769 \
  --output-mode hidden \
  --warmup 0 \
  --iters 1 \
  --format line \
  --mode session_decode
```

```bash
target/release/checkpoint_mixed_session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --layer-count 32 \
  --seq-len 32768 \
  --decode-len 1 \
  --max-seq-len 32769 \
  --output-mode hidden \
  --warmup 0 \
  --iters 1 \
  --format line \
  --mode session_prefill_decode
```

## Next Target

Recommended next work:

1. Add explicit runtime/session allocation attribution, split by model weights, full KV cache, prefill scratch, decode scratch, and benchmark readback buffers.
2. Reduce or release 32K prefill scratch after cache hydration when the session enters decode-only generation.
3. Revisit full-attention and linear-attention prefill scratch layout, especially the duplicated MLP and qkv intermediates.
4. Keep decode-kernel optimization secondary until prefill/scratch memory is under control; the measured 32K decode-only p50 is already two to three orders of magnitude smaller than prefill.
