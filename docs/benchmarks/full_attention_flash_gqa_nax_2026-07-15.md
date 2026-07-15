# Full-Attention Flash GQA NAX Kernel

Date: 2026-07-15

## Summary

This change replaces the Qwen3.5 full-attention prefill MPSGraph SDPA path with
a native Metal FlashAttention-style kernel when the model has `head_dim=256`
and GQA factor `4`.

The kernel uses a `BQ=64`, `BK=32` online-softmax schedule and Metal Performance
Primitives cooperative tensor operations. Q/K/V are produced directly in
head-major f16 storage, QK and PV use f16 accumulation, softmax state remains
f32, and the output is written as sequence-major f32. The path does not
materialize a quadratic score tensor.

The optimized kernel beats MPSGraph from 512 through 8192 tokens and beats the
freshly rebuilt MLX C++ NAX baseline at 8K, 16K, and 32K layer scope. It is also
enabled in the production full-attention prefill and mixed-session paths.

## Correctness

The runtime tests compare Flash GQA attention against the existing MPSGraph f16
path for both a partial tile (`seq_len=35`) and aligned long tiles
(`seq_len=512`). Both pass with absolute tolerance `3e-3`.

The safe API rejects unsupported head dimensions and GQA factors before Metal
dispatch. Non-Flash shapes continue through the existing attention path.

```bash
cargo test -p ironspark-runtime --test tensor_ops \
  causal_attention_f16_flash_from_f32 -- --nocapture
```

Result: `4 passed; 0 failed`.

## Operator Results

Both operators receive pre-converted f16 inputs. MPSGraph receives
sequence-major tensors; the Flash kernel receives the head-major layout that the
production QK/RoPE and V conversion stages now produce directly.

| seq_len | MPSGraph f16 p50/us | Flash GQA p50/us | Flash speedup |
| ---: | ---: | ---: | ---: |
| 512 | 1157.416 | 938.250 | 1.234x |
| 2048 | 3013.708 | 2139.209 | 1.409x |
| 4096 | 13393.084 | 7504.250 | 1.785x |
| 8192 | 72765.792 | 28757.542 | 2.530x |

A final independent release rerun at 8192 tokens measured `71942.625 us`
for MPSGraph and `28984.875 us` for Flash GQA, preserving a `2.482x` win.

Representative commands:

```bash
target/release/metal_dense_operator_bench \
  --op causal-attention-f16 --seq-len 8192 --warmup 3 --iters 7 --format line
target/release/metal_dense_operator_bench \
  --op causal-attention-f16-flash --seq-len 8192 --warmup 3 --iters 7 --format line
```

## MLX C++ NAX Baseline

The comparison binaries were rebuilt from MLX source commit `938006e4a` in the
isolated directory `target/mlxcpp_operator_bench-nax-20260715`. The build used
`/Users/xin/.local/mlx/mlx-env.sh`, Metal 400, and macOS deployment target 26.2.
The build generated `steel_attention_nax.air`, and all four native CTest smoke
tests passed.

```bash
source /Users/xin/.local/mlx/mlx-env.sh
cmake -S crates/ironspark-bench/native \
  -B target/mlxcpp_operator_bench-nax-20260715 \
  -DIRONSPARK_MLX_SOURCE_DIR=/Users/xin/workspace/iron-rivals/mlx \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_DEPLOYMENT_TARGET"
cmake --build target/mlxcpp_operator_bench-nax-20260715 --parallel 12
ctest --test-dir target/mlxcpp_operator_bench-nax-20260715 --output-on-failure
```

## Layer Results

The model is Qwen3.5-4B-MLX-4bit, full-attention layer 3. Results use a balanced
Metal versus MLX C++ NAX comparison.

| seq_len | scope | Metal p50/ms | MLX C++ NAX p50/ms | Metal speedup |
| ---: | --- | ---: | ---: | ---: |
| 8192 | residual | 43.776 | 101.016 | 2.308x |
| 8192 | block | 66.077 | 138.132 | 2.090x |
| 16384 | residual | 143.093 | 511.563 | 3.575x |
| 16384 | block | 188.954 | 587.043 | 3.107x |
| 32768 | residual | 494.634 | 2207.597 | 4.463x |
| 32768 | block | 586.781 | 2323.834 | 3.960x |

At 8K, the previous production MPSGraph residual baseline was `97.114 ms`; the
new production path is `43.776 ms`, a `2.218x` improvement.

## Session Results

The mixed session uses 32 layers with the Qwen plan of three linear-attention
layers followed by one full-attention layer.

| seq_len | mode | Metal p50/s | MLX C++ NAX p50/s | Metal speedup |
| ---: | --- | ---: | ---: | ---: |
| 8192 | `session_batched_prefill` | 6.608 | 23.642 | 3.578x |
| 8192 | `session_prefill_decode` | 6.585 | 23.341 | 3.545x |
| 32768 | `session_batched_prefill` | 42.043 | failed | n/a |

The fresh 32K MLX C++ NAX run still fails with:

```text
[metal::malloc] Resource limit (499000) exceeded
```

The 32K Metal run completes with `4,832,735,488` bytes of reported total
allocation. Relative to the previous GQA-aware MPSGraph session result of
`47.077 s`, the new session is `10.7%` faster.

## 32K Profile

| scope | Previous MPSGraph | Flash GQA | Improvement |
| --- | ---: | ---: | ---: |
| `causal_attention` | 1409 ms | 443.532 ms | 3.176x |
| full-attention stage total | 1750 ms | 773.987 ms | 2.261x |
| profile wall | 5.699 s | 4.734 s | 16.9% |

The remaining 32K full-attention profile is led by the Flash attention kernel,
followed by MLP projections and QKV projections. The native attention target is
complete; further session gains require work outside this kernel, primarily the
linear-attention family and projection paths.
