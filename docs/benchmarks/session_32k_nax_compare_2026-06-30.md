# Metal vs MLX C++ NAX Session Compare - 2026-06-30

## Summary

This pass compares the current ironspark Metal backend with the isolated MLX C++ NAX mixed-session benchmark for Qwen3.5-4B MLX 4-bit long-context session paths.

Key result:

- At `seq_len=8192`, Metal is faster than MLX C++ NAX for all measured session modes.
- At `seq_len=16384` and `seq_len=32768`, MLX C++ NAX does not complete the session prefill path on this machine; it fails with `[metal::malloc] Resource limit (499000) exceeded`.
- Metal completes both 16K and 32K session prefill and prefill+decode paths.
- The current 32K Metal `session_batched_prefill` result is `48.365 s` after the linear-attention recurrence optimization.

## Setup

- Branch: `perf/session-32k-nax-compare`
- Base: `dev` at `ecd2f86 perf(linear-attention): optimize 32k prefill recurrence`
- Model: `/Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit`
- Metal binary: `target/release/checkpoint_mixed_session_bench`
- Compare binary: `target/release/checkpoint_mixed_session_compare`
- MLX C++ binary: `target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench`
- MLX source checkout: `/Users/xin/workspace/iron-rivals/mlx`
- Layer count: `32`
- Layer plan: three linear-attention layers followed by one full-attention layer, repeated eight times
- Output mode: `hidden`
- `decode_len=1`
- `warmup=0`
- `iters=1`
- Raw logs: `/tmp/ironspark_session_nax_compare_2026-06-30`

The MLX C++ benchmark used here is the isolated `ironspark-bench/native` build, not ironmlx's installed MLX artifact. The existing build was validated with:

```text
ctest --test-dir target/mlxcpp_operator_bench --output-on-failure
100% tests passed, 0 tests failed out of 4
```

The MLX mixed-session smoke run emitted `backend=mlxcpp-nax`, and the build tree does not contain `MLX_METAL_NO_NAX`.

Important toolchain note: a fresh CMake configure on 2026-06-30 failed because the currently selected `/Applications/Xcode.app` cannot execute `xcrun metal`:

```text
error: cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain
MLX configured without NAX kernels
```

Therefore this comparison uses the already-built isolated NAX benchmark under `target/mlxcpp_operator_bench`. It still satisfies the isolation requirement, but fresh MLX C++ rebuilds require restoring the full Metal toolchain first.

## 8K Metal vs MLX C++ NAX

`checkpoint_mixed_session_compare` completed all three session modes at 8K:

| Mode | Metal p50 | MLX C++ NAX p50 | Metal speedup | Checksum abs diff |
| --- | ---: | ---: | ---: | ---: |
| `session_batched_prefill` | `7.204 s` | `25.785 s` | `3.579x` | `896.181` |
| `session_decode` | `54.447 ms` | `103.104 ms` | `1.894x` | `0.185` |
| `session_prefill_decode` | `7.211 s` | `23.069 s` | `3.199x` | `0.185` |

Observed compare rows:

```text
op=qwen_mixed_session mode=session_batched_prefill layer_count=32 seq_len=8192 decode_len=1 max_seq_len=8193 output_mode=hidden metal_p50_us=7204152.250 mlxcpp_p50_us=25784601.125 metal_speedup_vs_mlxcpp=3.579 output_checksum_abs_diff=896.181
op=qwen_mixed_session mode=session_decode layer_count=32 seq_len=8192 decode_len=1 max_seq_len=8193 output_mode=hidden metal_p50_us=54447.334 mlxcpp_p50_us=103103.750 metal_speedup_vs_mlxcpp=1.894 output_checksum_abs_diff=0.185
op=qwen_mixed_session mode=session_prefill_decode layer_count=32 seq_len=8192 decode_len=1 max_seq_len=8193 output_mode=hidden metal_p50_us=7210845.166 mlxcpp_p50_us=23068682.791 metal_speedup_vs_mlxcpp=3.199 output_checksum_abs_diff=0.185
```

The larger prefill checksum difference is expected to be interpreted as long-sequence accumulated numeric drift between backend implementations, not as a pass/fail correctness assertion. Decode checksum difference remains small after both backends build the same context.

## 16K Boundary

MLX C++ NAX failed before completing `session_batched_prefill`:

```text
mlxcpp_mixed_session_bench failed: [metal::malloc] Resource limit (499000) exceeded.
```

`session_decode` also failed with the same error because it must first build the 16K prefill state.

Metal completed the 16K modes:

| Mode | Metal p50 | Metal logical allocation | Model weights | Full KV | Linear state | Prefill scratch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `session_batched_prefill` | `15.712 s` | `22.622 GiB` | `11.377 GiB` | `1.000 GiB` | `0.049 GiB` | `10.195 GiB` |
| `session_decode` | `55.531 ms` | `22.622 GiB` | `11.377 GiB` | `1.000 GiB` | `0.049 GiB` | `10.195 GiB` |
| `session_prefill_decode` | `16.404 s` | `22.622 GiB` | `11.377 GiB` | `1.000 GiB` | `0.049 GiB` | `10.195 GiB` |

## 32K Boundary

MLX C++ NAX failed before completing `session_batched_prefill`:

```text
mlxcpp_mixed_session_bench failed: [metal::malloc] Resource limit (499000) exceeded.
```

Metal completed the 32K modes:

| Mode | Metal p50 | Metal logical allocation | Model weights | Full KV | Linear state | Prefill scratch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `session_batched_prefill` | `48.365 s` | `4.501 GiB` | `2.451 GiB` | `2.000 GiB` | `0.049 GiB` | `0 GiB` |
| `session_decode` | `135.210 ms` | `4.501 GiB` | `2.451 GiB` | `2.000 GiB` | `0.049 GiB` | `0 GiB` |
| `session_prefill_decode` | `53.298 s` | `4.501 GiB` | `2.451 GiB` | `2.000 GiB` | `0.049 GiB` | `0 GiB` |

The 32K allocation profile is lower than 16K because the current session runtime switches to the low-memory grouped temporary-fast upload path at 32K.

## 32K Layer-Family Breakdown

To attribute the remaining 32K Metal prefill time, a cumulative `layer_count=1..32` matrix was run for `session_batched_prefill` with the same model, sequence length, output mode, warmup, and iteration count.

Raw log:

```text
/tmp/ironspark_layer_family_2026-07-04/seq32768_layer_counts_1_32.log
```

Important interpretation: this is a single sequential cumulative matrix. Its final `layer_count=32` p50 was `54.452 s`, higher than the earlier standalone `48.365 s` 32-layer run, likely due to process, thermal, and runtime-state variance across a long benchmark series. The family attribution below uses only same-matrix adjacent differences, so the split is internally consistent even if the absolute final time differs from the earlier standalone run.

Adjacent-difference totals:

| Family | Layers | Estimated time | Share of matrix total | Average per layer |
| --- | ---: | ---: | ---: | ---: |
| Linear-attention plus first-layer fixed cost | `24` | `34.248 s` | `62.9%` | `1.427 s` |
| Full-attention | `8` | `20.204 s` | `37.1%` | `2.525 s` |
| Total | `32` | `54.452 s` | `100.0%` | `1.702 s` |

The first linear bucket includes common fixed work in the `layer_count=1` measurement, such as embedding and final hidden readback, because there is no `layer_count=0` row. That means the linear-family share is slightly overstated and the pure transformer-layer share for linear layers is slightly lower than `62.9%`.

Per-layer adjacent deltas:

| Layer | Kind | Cumulative | Delta |
| ---: | --- | ---: | ---: |
| 1 | linear | `1.465 s` | `1.465 s` |
| 2 | linear | `2.721 s` | `1.256 s` |
| 3 | linear | `4.010 s` | `1.290 s` |
| 4 | full | `6.104 s` | `2.094 s` |
| 5 | linear | `7.686 s` | `1.582 s` |
| 6 | linear | `8.872 s` | `1.186 s` |
| 7 | linear | `10.474 s` | `1.603 s` |
| 8 | full | `13.222 s` | `2.748 s` |
| 9 | linear | `14.064 s` | `0.841 s` |
| 10 | linear | `16.441 s` | `2.377 s` |
| 11 | linear | `17.525 s` | `1.085 s` |
| 12 | full | `20.159 s` | `2.634 s` |
| 13 | linear | `21.555 s` | `1.396 s` |
| 14 | linear | `21.940 s` | `0.385 s` |
| 15 | linear | `23.684 s` | `1.745 s` |
| 16 | full | `26.344 s` | `2.659 s` |
| 17 | linear | `27.409 s` | `1.065 s` |
| 18 | linear | `28.845 s` | `1.436 s` |
| 19 | linear | `30.644 s` | `1.799 s` |
| 20 | full | `33.300 s` | `2.655 s` |
| 21 | linear | `35.008 s` | `1.708 s` |
| 22 | linear | `36.317 s` | `1.309 s` |
| 23 | linear | `37.273 s` | `0.956 s` |
| 24 | full | `40.420 s` | `3.147 s` |
| 25 | linear | `42.017 s` | `1.597 s` |
| 26 | linear | `43.080 s` | `1.063 s` |
| 27 | linear | `45.613 s` | `2.533 s` |
| 28 | full | `47.079 s` | `1.466 s` |
| 29 | linear | `49.375 s` | `2.296 s` |
| 30 | linear | `50.209 s` | `0.834 s` |
| 31 | linear | `51.652 s` | `1.442 s` |
| 32 | full | `54.452 s` | `2.800 s` |

Group-level deltas for the model's repeated `linear,linear,linear,full` rhythm:

| Group | Three linear layers | One full layer | Group total | Full share |
| ---: | ---: | ---: | ---: | ---: |
| 1 | `4.010 s` | `2.094 s` | `6.104 s` | `34.3%` |
| 2 | `4.370 s` | `2.748 s` | `7.119 s` | `38.6%` |
| 3 | `4.303 s` | `2.634 s` | `6.937 s` | `38.0%` |
| 4 | `3.525 s` | `2.659 s` | `6.185 s` | `43.0%` |
| 5 | `4.301 s` | `2.655 s` | `6.956 s` | `38.2%` |
| 6 | `3.973 s` | `3.147 s` | `7.121 s` | `44.2%` |
| 7 | `5.193 s` | `1.466 s` | `6.659 s` | `22.0%` |
| 8 | `4.572 s` | `2.800 s` | `7.372 s` | `38.0%` |

Conclusion from this attribution:

- Total remaining 32K prefill time is still larger in the linear-attention family because there are 24 linear layers.
- Full-attention is the heavier per-layer family: average full layer is about `1.77x` the average linear bucket (`2.525 s` vs `1.427 s`), even before subtracting fixed overhead from the first linear bucket.
- The next highest-leverage optimization target should be full-attention prefill internals, especially MPSGraph SDPA / causal mask / GQA tile overhead, while keeping linear-attention profiling around for regressions and outlier investigation.

## Commands

8K compare:

```bash
target/release/checkpoint_mixed_session_compare \
  --metal-bin target/release/checkpoint_mixed_session_bench \
  --mlxcpp-bin target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --layer-count 32 \
  --seq-len 8192 \
  --decode-len 1 \
  --max-seq-len 8193 \
  --output-mode hidden \
  --mode session_batched_prefill,session_prefill_decode,session_decode \
  --warmup 0 \
  --iters 1 \
  --repeats 1 \
  --format line \
  --order balanced
```

16K and 32K Metal-only:

```bash
target/release/checkpoint_mixed_session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --layer-count 32 \
  --seq-len <16384|32768> \
  --decode-len 1 \
  --max-seq-len <16385|32769> \
  --output-mode hidden \
  --mode session_batched_prefill,session_prefill_decode,session_decode \
  --warmup 0 \
  --iters 1 \
  --format line
```

MLX C++ failure repro:

```bash
target/mlxcpp_operator_bench/mlxcpp_mixed_session_bench \
  --model-dir /Users/xin/.ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit \
  --layer-count 32 \
  --seq-len <16384|32768> \
  --decode-len 1 \
  --max-seq-len <16385|32769> \
  --output-mode hidden \
  --mode session_batched_prefill \
  --warmup 0 \
  --iters 1 \
  --format line
```

## Conclusion

For the current Qwen3.5-4B long-prompt session workload, the Metal backend now shows clear performance potential versus MLX C++ NAX:

- At 8K, Metal is substantially faster in direct session-level comparison.
- At 16K and 32K, MLX C++ NAX hits a Metal allocation/resource boundary while Metal completes.
- The 32K Metal prefill path is now in the tens-of-seconds range after the linear-attention recurrence optimization, not the previous 90-second range.

The next optimization target should shift from proving Metal potential to improving the remaining Metal long-context path itself. After the layer-family breakdown, full-attention prefill internals are the best next candidate: they account for about `37%` of the 32K matrix total while representing only `8` of `32` layers, and each full-attention layer is much heavier than an average linear-attention layer.
