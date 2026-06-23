# MLX C++ Operator Bench

This directory contains the native MLX C++ benchmark entry point for comparing
NAX-enabled MLX C++ against ironspark Metal operator kernels.

`mlxcpp_operator_bench.cc` links MLX C++ directly and measures the public
`mlx::core::quantized_matmul` q4 affine path. The CMake project builds MLX from
source in this build tree instead of using ironmlx's installed or previously
built MLX artifacts.

- backend id: `mlxcpp-nax`
- op: `q4_linear`
- shapes: `qwen35_hidden`, `qwen35_mlp_up`, `qwen35_mlp_down`
- timing contract: warmup iterations followed by measured iterations
- output contract: same line/json fields as `metal_operator_bench`

Build:

```bash
cmake -S crates/ironspark-bench/native -B target/mlxcpp_operator_bench \
  -DIRONSPARK_MLX_SOURCE_DIR=/Users/xin/workspace/iron-rivals/mlx
cmake --build target/mlxcpp_operator_bench --parallel "$(sysctl -n hw.ncpu)"
ctest --test-dir target/mlxcpp_operator_bench --output-on-failure
```

Run:

```bash
target/mlxcpp_operator_bench/mlxcpp_operator_bench \
  --shape qwen35_hidden --batch 1 --warmup 10 --iters 100 --format json
```

Compare with the ironspark Metal operator bench:

```bash
cargo build --release
target/release/operator_compare \
  --shape qwen35_hidden --shape qwen35_mlp_up --shape qwen35_mlp_down \
  --batch 1,4 --warmup 1 --iters 5 --format line
```

The configure step fails if MLX sets `MLX_METAL_NO_NAX`, because ironspark only
uses this binary as a production-relevant NAX-enabled baseline. Use full Xcode
with macOS SDK 26.2+ / Metal 400+ when building this benchmark.
