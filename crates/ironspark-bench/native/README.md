# MLX C++ Operator Bench

This directory contains the native MLX C++ benchmark entry point for comparing
NAX-enabled MLX C++ against ironspark Metal operator kernels.

The current `mlxcpp_operator_bench.cc` is a standalone CLI skeleton. It fixes
the benchmark contract without linking MLX yet:

- backend id: `mlxcpp-nax`
- op: `q4_linear`
- shapes: `qwen35_hidden`, `qwen35_mlp_up`, `qwen35_mlp_down`
- timing contract: warmup iterations followed by measured iterations
- output contract: same line/json fields as `metal_operator_bench`

Build the skeleton:

```bash
cmake -S crates/ironspark-bench/native -B target/mlxcpp_operator_bench
cmake --build target/mlxcpp_operator_bench
```

Before using it for performance data, wire this binary directly to the same
NAX-enabled MLX C++ build used by ironmlx and include an MLX synchronization
point inside each measured iteration.
