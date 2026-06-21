# ironspark-proto

Prototype workspace for a Metal-native local inference runtime.

## Scope

- First target model: `Qwen3.5-4B-MLX-4bit`
- First inference mode: text-only, batch 1, greedy decode
- First backend: Metal through `ironspark-runtime`
- Future backend direction: CUDA or other accelerators behind the same runtime boundary

## Workspace

- `crates/ironspark-runtime`: low-level runtime boundary for tensors, buffers, command submission, kernels, and backend modules.
- `crates/ironspark-qwen`: Qwen inference prototype built on top of `ironspark-runtime`.

This repository is intentionally a prototype. It is separate from `ironmlx-backend` so the Metal-native runtime can be validated without disturbing the MLX C++ implementation.

## Operator Benchmarks

Run the Metal operator benchmark example:

```bash
cargo run -p ironspark-runtime --example metal_ops_bench --features metal --release
```

The example prints one structured line per benchmark case. `mode=high_level` includes tensor/output allocation through the public runtime API. `mode=micro` preallocates buffers and times only command encoding, submission, and completion for the operator dispatch. `linear_q4 mode=reference` measures temporary CPU dequantization plus dense `linear_f32`. `linear_q4 mode=fused_high_level` uses uploaded q4 weights and dispatches the fused Metal kernel through the public runtime API. `linear_q4 mode=fused_micro` preallocates input, q4 weights, bias, and output buffers, then times only fused q4 command encoding, submission, and completion.

The benchmark also includes Qwen3.5-4B-shaped q4 micro profiles:

- hidden size: `2560`
- intermediate size: `9216`
- q4 group size: `64`
- decode profiles: attention projection, MLP up/gate projection, and MLP down projection
- prefill profiles: the same projection shapes with `4` tokens
- attention micro profiles: RoPE prefill, causal attention prefill, raw decode attention over a `128`-token KV cache, and cached decode attention using a device-resident KV buffer
- first threadgroup-optimized kernels: RMSNorm row reduction, fused q4 linear input-feature reduction, causal attention shared-score softmax, and decode attention shared-score softmax

## Q4 Format Notes

The current q4 path models MLX-style affine group-wise quantization:

```text
value = code * scale[group] + bias[group]
```

The target `mlx-community/Qwen3.5-4B-MLX-4bit` model card identifies the checkpoint as 4-bit with group size 64. MLX documents `quantized_matmul` weights as affine grouped quantization with q4 codes packed in unsigned 32-bit integers. `Q4AffineMatrix::from_mlx_u32_words` accepts that documented container shape and converts it into the runtime's internal two-nibbles-per-byte layout used by the first Metal kernel.

Real checkpoint header validation for `mlx-community/Qwen3.5-4B-MLX-4bit` confirms the MLX SafeTensors layout:

- q4 tensor names are triplets: `<base>.weight`, `<base>.scales`, `<base>.biases`
- `.weight` dtype is `U32` with shape `[out_features, in_features / 8]`
- `.scales` and `.biases` dtype is `BF16` with shape `[out_features, in_features / group_size]`
- MLX 4-bit unpacking reads each `U32` word least-significant nibble first

Validate a local checkpoint header after downloading the model:

```bash
cargo run -p ironspark-qwen --example validate_mlx_checkpoint --release -- \
  /path/to/Qwen3.5-4B-MLX-4bit/config.json \
  /path/to/Qwen3.5-4B-MLX-4bit/model.safetensors
```

Validate a real full-attention layer slice against the Metal correctness path:

```bash
cargo run -p ironspark-qwen --example validate_full_attention_layer --release -- \
  /path/to/Qwen3.5-4B-MLX-4bit/config.json \
  /path/to/Qwen3.5-4B-MLX-4bit/model.safetensors \
  3 \
  2
```

This validator also prints one-shot reference/Metal latency for the checked attention residual slice and full transformer block slice, plus short Metal benchmark lines for both paths.

Validate a real linear-attention layer checkpoint layout against config-derived shapes:

```bash
cargo run -p ironspark-qwen --example validate_linear_attention_layer --release -- \
  /path/to/Qwen3.5-4B-MLX-4bit/config.json \
  /path/to/Qwen3.5-4B-MLX-4bit/model.safetensors \
  0
```

For `Qwen3.5-4B-MLX-4bit`, layer 0 validates with `in_proj_qkv=[8192,2560]`, `in_proj_z=[4096,2560]`, `in_proj_a=[32,2560]`, `in_proj_b=[32,2560]`, `out_proj=[2560,4096]`, `conv1d.weight=[8192,4,1]`, `A_log=[32]`, `dt_bias=[32]`, and `norm.weight=[128]`.

The validator checks representative embedding, linear attention, full attention, and MLP q4 triplets for the target checkpoint. It also locally loads one q4 tensor payload, `language_model.model.layers.3.mlp.gate_proj`, by reading only that tensor's `U32` weight range and `BF16` scale/bias ranges into `Q4AffineMatrix`.

The qwen loader also has layer-level q4 helpers for full-attention and linear-attention layers. These helpers load only the layer's q4 projection triplets into `Q4AffineMatrix` values and do not materialize the full checkpoint. Non-q4 BF16/F32 tensors can be loaded into f32 vectors, and the loader has dense-weight helpers for the layer norm and linear-attention support tensors used by the target checkpoint.

`ironspark-qwen::model` now assembles text-model weights from the MLX config `layer_types`: q4 embeddings, per-layer q4 projection weights, per-layer dense weights, and the final model norm.

The first forward path is in `ironspark-qwen::forward`: it can run the Qwen post-attention MLP residual subpath with RMSNorm, q4 gate/up/down projections, SiLU gating, and residual addition. The reference path is CPU-oriented and correctness-first. The Metal fused path runs RMSNorm, q4 projections, SiLU/mul, and residual add through `ironspark-runtime` Metal kernels, with a single readback at the end for validation.

The full-attention path now has correctness-first prefill and single-token decode paths: q_proj is treated as interleaved per-head `[q, gate]` blocks, q/k projections are normalized per head, MLX-style non-traditional RoPE is applied, causal scaled dot-product attention computes prefill context, and decode attention can read from either a CPU-owned KV cache or a device-resident Metal KV cache. Output gating plus o_proj produces the attention output. The reference path is CPU-oriented; the Metal path uses correctness-first RoPE, causal-attention, decode-attention, q4 projection, cache append, and gating kernels. The tensor-level full-attention Metal path keeps prelude, context, output projection, attention residual, post-attention RMSNorm, MLP, and final residual on device, with readback only at validation/API boundaries. Tile/threadgroup optimization is still next-stage work.
