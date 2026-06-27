# 32K Session Decode Memory Diagnostics - 2026-06-27

## 结论

32K mixed-session 的当前主要瓶颈不是单 token decode，而是 prefill latency 和 prefill/session 常驻内存。

关键结果：

- 32K `session_decode` 单 token decode p50 为 `96.676 ms`。
- 32K `session_batched_prefill` p50 为 `82890.047 ms`。
- 32K `session_prefill_decode` p50 为 `83272.836 ms`，基本等同于 prefill。
- 进程 RSS 峰值为 `20.13-20.71 GB`；decode / prefill+decode 相比纯 prefill 只高约 `0.58 GB`。
- 采样期间 `pageouts` 没有增加，因此这次 Metal-only 32K 运行没有观察到系统换页瓶颈。
- Instrumented allocation attribution 显示 session 当前持有的 Rust-owned Metal buffer 逻辑总量为 `37.684 GiB`，其中 prefill scratch 为 `24.258 GiB`。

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
- Instrumented allocation log: `/tmp/ironspark_32k_allocation_2026-06-27/mixed_session_allocation.log`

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

## Instrumented Allocation Results

`feat/session-allocation-attribution` adds explicit session allocation attribution to `checkpoint_mixed_session_bench`. The values below are Rust-owned Metal buffer logical byte counts, not macOS resident pages.

| mode | p50 | total | model weights | full KV cache | linear state cache | prefill scratch | decode scratch | readback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `session_batched_prefill` | `82555.169 ms` | `37.684 GiB` | `11.377 GiB` | `2.000 GiB` | `0.049 GiB` | `24.258 GiB` | `0.001 GiB` | `0.312 GiB` |
| `session_decode` | `91.557 ms` | `37.684 GiB` | `11.377 GiB` | `2.000 GiB` | `0.049 GiB` | `24.258 GiB` | `0.001 GiB` | `0.000 GiB` |
| `session_prefill_decode` | `82866.083 ms` | `37.684 GiB` | `11.377 GiB` | `2.000 GiB` | `0.049 GiB` | `24.258 GiB` | `0.001 GiB` | `0.000 GiB` |

Raw byte counts:

| category | bytes |
| --- | ---: |
| total | `40463347968` |
| model weights | `12215848960` |
| full KV cache | `2147549184` |
| linear state cache | `52690944` |
| prefill scratch | `26046627840` |
| decode scratch | `631040` |
| prefill hidden readback | `335544320` |
| decode hidden readback | `10240` |

This attribution explains why all three session modes report the same session allocation total: after a 32K prefill, the session keeps the prefill scratch alive for reuse. That is useful for repeated prefill benchmarks but wasteful once a generation session enters decode-only continuation.

If prefill scratch is released after cache hydration and before decode-only generation, the logical session allocation would drop by `24.258 GiB`, from `37.684 GiB` to about `13.426 GiB`:

```text
37.684 GiB total - 24.258 GiB prefill scratch = 13.426 GiB decode-resident session state
```

That makes prefill scratch release the clearest next memory optimization. It is much larger than the full KV cache (`2.000 GiB`) and decode scratch (`0.001 GiB`).

## Prefill Scratch Release Validation

`feat/session-prefill-scratch-release` adds `QwenMlxMetalSession::release_prefill_scratch()` and a `checkpoint_mixed_session_bench` flag:

```text
--release-prefill-scratch-before-decode
```

The release call drops both session-level prefill scratch stores:

- `prefill_scratch`
- `full_attention_prefill_scratch`

32K release-enabled results:

| mode | p50 | allocation total | prefill scratch | peak RSS | final sampled RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| `session_decode` | `109.746 ms` | `13.427 GiB` | `0.000 GiB` | `20711.219 MB` | `20711.203 MB` |
| `session_prefill_decode` | `84131.657 ms` | `13.427 GiB` | `0.000 GiB` | `20703.594 MB` | `11101.438 MB` |

Raw release-enabled logs:

- `/tmp/ironspark_32k_release_2026-06-27/session_decode.log`
- `/tmp/ironspark_32k_release_2026-06-27/session_prefill_decode.log`
- `/tmp/ironspark_32k_release_2026-06-27/summary.jsonl`

Important interpretation:

- The session logical allocation drop is confirmed: `37.684 GiB` -> `13.427 GiB`.
- `allocation_prefill_scratch_bytes=0` in both release-enabled decode modes.
- Peak RSS does not improve, because the peak occurs during 32K prefill before scratch is released.
- End-of-process RSS can drop after release, but the observed behavior differs by path: `session_prefill_decode` sampled down to about `11.10 GB`, while `session_decode` remained near the earlier peak in the final sample. That means RSS must be treated as allocator/runtime-residency evidence, not as a direct mirror of session-owned logical buffers.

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

The instrumented totals refine the earlier shape estimate:

- Full KV cache estimate matches runtime attribution: about `2.000 GiB`.
- Prefill scratch attribution is `24.258 GiB`, close to the earlier combined full/linear scratch estimate.
- Model weight upload is a major resident category in logical buffer terms: `11.377 GiB`, because the runtime keeps q4 packed/scales/biases plus dequantized f16 projection caches and concatenated f16 projection buffers.
- Logical Metal buffer bytes exceed RSS because they measure requested Metal buffer sizes, while RSS measures resident process pages.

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

Instrumented allocation pass:

```bash
target/release/checkpoint_mixed_session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --layer-count 32 \
  --seq-len 32768 \
  --decode-len 1 \
  --max-seq-len 32769 \
  --output-mode hidden \
  --mode session_batched_prefill,session_decode,session_prefill_decode \
  --warmup 0 \
  --iters 1 \
  --format line
```

Release-enabled allocation/RSS pass:

```bash
target/release/checkpoint_mixed_session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --layer-count 32 \
  --seq-len 32768 \
  --decode-len 1 \
  --max-seq-len 32769 \
  --output-mode hidden \
  --mode session_decode \
  --release-prefill-scratch-before-decode \
  --warmup 0 \
  --iters 1 \
  --format line
```

## Next Target

Recommended next work:

1. Decide whether production generation should call `release_prefill_scratch()` by default after prefill, or expose it as an explicit memory-pressure policy knob.
2. Investigate why RSS release behavior differs between `session_decode` and `session_prefill_decode`; likely candidates are Metal resource caching, command buffer lifetime, or benchmark-owned session lifetime.
3. Revisit full-attention and linear-attention prefill scratch layout, especially duplicated MLP and qkv intermediates, because peak RSS still occurs before release.
4. Keep decode-kernel optimization secondary until prefill/scratch memory is under control; the measured 32K decode-only p50 is already two to three orders of magnitude smaller than prefill.
