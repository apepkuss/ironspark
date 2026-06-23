#define IRONSPARK_MLXCPP_FULL_ATTENTION_NO_MAIN
#include "mlxcpp_full_attention_layer_bench.cc"

namespace {

constexpr std::string_view kSessionOp = "qwen_session";

struct SessionOptions {
  std::string model_dir;
  std::size_t full_layer = 3;
  std::size_t seq_len = 2;
  std::size_t decode_len = 1;
  std::size_t max_seq_len = 8;
  std::size_t warmup = 10;
  std::size_t iters = 100;
  std::string output_mode = "hidden";
  std::string format = "line";
};

struct SessionModelWeights {
  Q4Weight embed_tokens;
  LayerWeights layer;
  DenseWeight norm_weight;
};

struct FullPrefillCache {
  mx::array output;
  mx::array k_cache;
  mx::array v_cache;
};

struct SessionBenchRecord {
  std::string mode;
  std::string shape;
  std::size_t full_layer;
  std::size_t seq_len;
  std::size_t decode_len;
  std::size_t max_seq_len;
  std::string output_mode;
  std::size_t warmup;
  std::size_t iters;
  LatencyStats latency;
  double output_checksum;
  double output_abs_checksum;
};

void print_session_usage() {
  std::cout
      << "usage: mlxcpp_full_session_bench --model-dir PATH "
      << "[--full-layer N] [--seq-len N] [--decode-len N] "
      << "[--max-seq-len N] [--output-mode hidden|last-logits|logits] "
      << "[--warmup N] [--iters N] [--format line|json]\n";
}

bool parse_output_mode(const std::string& value, std::string* output) {
  if (value != "hidden" && value != "last-logits" && value != "logits") {
    std::cerr << "output-mode must be hidden, last-logits, or logits\n";
    return false;
  }
  *output = value;
  return true;
}

bool parse_session_options(int argc, char** argv, SessionOptions* options) {
  for (int index = 1; index < argc; ++index) {
    const std::string arg = argv[index];
    std::string value;
    if (arg == "--help" || arg == "-h") {
      print_session_usage();
      std::exit(0);
    } else if (arg == "--model-dir") {
      if (!next_value(argc, argv, &index, "--model-dir", &value)) {
        return false;
      }
      options->model_dir = value;
    } else if (arg == "--full-layer") {
      if (!next_value(argc, argv, &index, "--full-layer", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value()) {
        std::cerr << "full-layer must be a non-negative integer\n";
        return false;
      }
      options->full_layer = *parsed;
    } else if (arg == "--seq-len") {
      if (!next_value(argc, argv, &index, "--seq-len", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value() || *parsed == 0) {
        std::cerr << "seq-len must be a positive integer\n";
        return false;
      }
      options->seq_len = *parsed;
    } else if (arg == "--decode-len") {
      if (!next_value(argc, argv, &index, "--decode-len", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value() || *parsed == 0) {
        std::cerr << "decode-len must be a positive integer\n";
        return false;
      }
      options->decode_len = *parsed;
    } else if (arg == "--max-seq-len") {
      if (!next_value(argc, argv, &index, "--max-seq-len", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value() || *parsed == 0) {
        std::cerr << "max-seq-len must be a positive integer\n";
        return false;
      }
      options->max_seq_len = *parsed;
    } else if (arg == "--output-mode") {
      if (!next_value(argc, argv, &index, "--output-mode", &value) ||
          !parse_output_mode(value, &options->output_mode)) {
        return false;
      }
    } else if (arg == "--warmup") {
      if (!next_value(argc, argv, &index, "--warmup", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value()) {
        std::cerr << "warmup must be a non-negative integer\n";
        return false;
      }
      options->warmup = *parsed;
    } else if (arg == "--iters") {
      if (!next_value(argc, argv, &index, "--iters", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value() || *parsed == 0) {
        std::cerr << "iters must be a positive integer\n";
        return false;
      }
      options->iters = *parsed;
    } else if (arg == "--format") {
      if (!next_value(argc, argv, &index, "--format", &value)) {
        return false;
      }
      if (value != "line" && value != "json") {
        std::cerr << "format must be line or json\n";
        return false;
      }
      options->format = value;
    } else {
      std::cerr << "unknown mlxcpp_full_session_bench argument " << arg << "\n";
      return false;
    }
  }
  if (options->model_dir.empty()) {
    std::cerr << "--model-dir is required\n";
    return false;
  }
  if (options->seq_len + options->decode_len > options->max_seq_len) {
    std::cerr << "max-seq-len must be >= seq-len + decode-len\n";
    return false;
  }
  return true;
}

SessionModelWeights load_session_model_weights(
    const fs::path& snapshot_dir,
    std::size_t full_layer,
    const QwenConfig& config,
    mx::Stream stream) {
  return {
      load_q4_weight(
          snapshot_dir,
          "language_model.model.embed_tokens",
          config,
          stream),
      load_layer_weights(snapshot_dir, full_layer, config, stream),
      load_dense_weight(snapshot_dir, "language_model.model.norm.weight", stream),
  };
}

std::vector<std::uint32_t> token_ids(std::size_t len, std::uint32_t start) {
  std::vector<std::uint32_t> ids;
  ids.reserve(len);
  for (std::size_t index = 0; index < len; ++index) {
    ids.push_back(start + static_cast<std::uint32_t>(index));
  }
  return ids;
}

mx::array indices_array(const std::vector<std::uint32_t>& ids, mx::Stream stream) {
  auto indices = mx::array(ids.begin(), shape({ids.size()}), mx::uint32);
  return mx::copy(indices, stream);
}

mx::array dequantize_q4_weight(
    const Q4Weight& weight,
    const QwenConfig& config,
    mx::Stream stream) {
  const std::optional<mx::array> biases{weight.biases};
  return mx::dequantize(
      weight.weight,
      weight.scales,
      biases,
      static_cast<int>(config.group_size),
      static_cast<int>(config.bits),
      "affine",
      std::nullopt,
      mx::float32,
      stream);
}

mx::array embed_tokens(
    const SessionModelWeights& weights,
    const QwenConfig& config,
    const std::vector<std::uint32_t>& ids,
    mx::Stream stream) {
  auto embedding = dequantize_q4_weight(weights.embed_tokens, config, stream);
  auto indices = indices_array(ids, stream);
  return mx::take(embedding, indices, 0, stream);
}

mx::array last_hidden_row(
    const mx::array& hidden,
    std::size_t seq_len,
    mx::Stream stream) {
  const std::vector<std::uint32_t> index{static_cast<std::uint32_t>(seq_len - 1)};
  return mx::take(hidden, indices_array(index, stream), 0, stream);
}

mx::array tied_logits(
    const mx::array& hidden,
    const SessionModelWeights& weights,
    const QwenConfig& config,
    mx::Stream stream) {
  return q4_linear(hidden, weights.embed_tokens, config, stream);
}

mx::array apply_rope_with_offset(
    const mx::array& input,
    std::size_t seq_len,
    std::size_t heads,
    const QwenConfig& config,
    std::size_t offset,
    mx::Stream stream) {
  auto heads_input = to_attention_heads(input, seq_len, heads, config.head_dim, stream);
  return mx::fast::rope(
      heads_input,
      static_cast<int>(config.rotary_dim),
      false,
      config.rope_theta,
      1.0f,
      static_cast<int>(offset),
      std::nullopt,
      stream);
}

mx::array attention_context_from_heads(
    const mx::array& q_rope,
    const mx::array& k_heads,
    const mx::array& v_heads,
    const QwenConfig& config,
    std::size_t q_seq_len,
    std::string_view mask_mode,
    mx::Stream stream) {
  auto context_heads = mx::fast::scaled_dot_product_attention(
      q_rope,
      k_heads,
      v_heads,
      1.0f / std::sqrt(static_cast<float>(config.head_dim)),
      std::string(mask_mode),
      std::nullopt,
      std::nullopt,
      stream);
  return from_attention_heads(
      context_heads, q_seq_len, config.num_attention_heads, config.head_dim, stream);
}

FullPrefillCache full_attention_block_prefill_with_cache(
    const mx::array& input,
    const LayerWeights& weights,
    const QwenConfig& config,
    std::size_t seq_len,
    mx::Stream stream) {
  auto attention_input =
      rms_norm(input, weights.input_layernorm_weight, config.rms_norm_eps, stream);
  auto q_and_gate = q4_linear(attention_input, weights.q_proj, config, stream);
  auto [q_raw, q_gate] = split_q_gate(q_and_gate, config, seq_len, stream);
  auto q = rms_norm(q_raw, weights.q_norm_weight, config.rms_norm_eps, stream);
  auto k = q4_linear(attention_input, weights.k_proj, config, stream);
  k = mx::reshape(
      k,
      shape({seq_len * config.num_key_value_heads, config.head_dim}),
      stream);
  k = rms_norm(k, weights.k_norm_weight, config.rms_norm_eps, stream);
  auto v = q4_linear(attention_input, weights.v_proj, config, stream);
  v = mx::reshape(
      v,
      shape({seq_len * config.num_key_value_heads, config.head_dim}),
      stream);

  auto q_rope = apply_rope_with_offset(
      q, seq_len, config.num_attention_heads, config, 0, stream);
  auto k_rope = apply_rope_with_offset(
      k, seq_len, config.num_key_value_heads, config, 0, stream);
  auto v_heads =
      to_attention_heads(v, seq_len, config.num_key_value_heads, config.head_dim, stream);
  auto context = attention_context_from_heads(
      q_rope, k_rope, v_heads, config, seq_len, "causal", stream);
  auto gated_context = gated_attention_context(q_gate, context, config, seq_len, stream);
  auto attention = q4_linear(gated_context, weights.o_proj, config, stream);
  auto attention_residual = mx::add(input, attention, stream);
  auto mlp_input = rms_norm(
      attention_residual,
      weights.post_attention_layernorm_weight,
      config.rms_norm_eps,
      stream);
  auto gate = q4_linear(mlp_input, weights.mlp_gate_proj, config, stream);
  auto up = q4_linear(mlp_input, weights.mlp_up_proj, config, stream);
  auto activated = silu_mul(gate, up, stream);
  auto mlp = q4_linear(activated, weights.mlp_down_proj, config, stream);
  return {
      mx::add(attention_residual, mlp, stream),
      std::move(k_rope),
      std::move(v_heads),
  };
}

FullPrefillCache full_attention_block_decode_with_cache(
    const mx::array& input,
    const LayerWeights& weights,
    const QwenConfig& config,
    const FullPrefillCache& cache,
    std::size_t cache_seq_len,
    mx::Stream stream) {
  auto attention_input =
      rms_norm(input, weights.input_layernorm_weight, config.rms_norm_eps, stream);
  auto q_and_gate = q4_linear(attention_input, weights.q_proj, config, stream);
  auto [q_raw, q_gate] = split_q_gate(q_and_gate, config, 1, stream);
  auto q = rms_norm(q_raw, weights.q_norm_weight, config.rms_norm_eps, stream);
  auto k = q4_linear(attention_input, weights.k_proj, config, stream);
  k = mx::reshape(k, shape({config.num_key_value_heads, config.head_dim}), stream);
  k = rms_norm(k, weights.k_norm_weight, config.rms_norm_eps, stream);
  auto v = q4_linear(attention_input, weights.v_proj, config, stream);
  v = mx::reshape(v, shape({config.num_key_value_heads, config.head_dim}), stream);

  auto q_rope = apply_rope_with_offset(
      q, 1, config.num_attention_heads, config, cache_seq_len, stream);
  auto k_rope = apply_rope_with_offset(
      k, 1, config.num_key_value_heads, config, cache_seq_len, stream);
  auto v_heads = to_attention_heads(v, 1, config.num_key_value_heads, config.head_dim, stream);
  auto k_cache = mx::concatenate({cache.k_cache, k_rope}, 2, stream);
  auto v_cache = mx::concatenate({cache.v_cache, v_heads}, 2, stream);
  auto context =
      attention_context_from_heads(q_rope, k_cache, v_cache, config, 1, "", stream);
  auto gated_context = gated_attention_context(q_gate, context, config, 1, stream);
  auto attention = q4_linear(gated_context, weights.o_proj, config, stream);
  auto attention_residual = mx::add(input, attention, stream);
  auto mlp_input = rms_norm(
      attention_residual,
      weights.post_attention_layernorm_weight,
      config.rms_norm_eps,
      stream);
  auto gate = q4_linear(mlp_input, weights.mlp_gate_proj, config, stream);
  auto up = q4_linear(mlp_input, weights.mlp_up_proj, config, stream);
  auto activated = silu_mul(gate, up, stream);
  auto mlp = q4_linear(activated, weights.mlp_down_proj, config, stream);
  return {
      mx::add(attention_residual, mlp, stream),
      std::move(k_cache),
      std::move(v_cache),
  };
}

FullPrefillCache run_prefill_cache(
    const SessionModelWeights& weights,
    const QwenConfig& config,
    const std::vector<std::uint32_t>& prefix,
    mx::Stream stream) {
  auto hidden = embed_tokens(weights, config, prefix, stream);
  auto cache = full_attention_block_prefill_with_cache(
      hidden, weights.layer, config, prefix.size(), stream);
  cache.output = rms_norm(cache.output, weights.norm_weight, config.rms_norm_eps, stream);
  return cache;
}

FullPrefillCache run_decode_cache(
    const SessionModelWeights& weights,
    const QwenConfig& config,
    const FullPrefillCache& cache,
    std::size_t cache_seq_len,
    std::uint32_t token,
    mx::Stream stream) {
  auto hidden = embed_tokens(weights, config, std::vector<std::uint32_t>{token}, stream);
  auto next_cache = full_attention_block_decode_with_cache(
      hidden, weights.layer, config, cache, cache_seq_len, stream);
  next_cache.output =
      rms_norm(next_cache.output, weights.norm_weight, config.rms_norm_eps, stream);
  return next_cache;
}

mx::array select_session_output(
    const mx::array& hidden,
    const SessionModelWeights& weights,
    const QwenConfig& config,
    const std::string& output_mode,
    std::size_t seq_len,
    mx::Stream stream) {
  if (output_mode == "hidden") {
    return hidden;
  }
  if (output_mode == "last-logits") {
    return tied_logits(last_hidden_row(hidden, seq_len, stream), weights, config, stream);
  }
  return tied_logits(hidden, weights, config, stream);
}

mx::array run_prefill_output(
    const SessionModelWeights& weights,
    const QwenConfig& config,
    const std::vector<std::uint32_t>& prefix,
    const std::string& output_mode,
    mx::Stream stream) {
  auto cache = run_prefill_cache(weights, config, prefix, stream);
  return select_session_output(
      cache.output, weights, config, output_mode, prefix.size(), stream);
}

mx::array run_decode_output_after_prefill(
    const SessionModelWeights& weights,
    const QwenConfig& config,
    const std::vector<std::uint32_t>& prefix,
    std::uint32_t token,
    const std::string& output_mode,
    mx::Stream stream) {
  auto cache = run_prefill_cache(weights, config, prefix, stream);
  mx::eval(std::vector<mx::array>{cache.output, cache.k_cache, cache.v_cache});
  mx::synchronize(stream);
  auto decoded = run_decode_cache(weights, config, cache, prefix.size(), token, stream);
  return select_session_output(decoded.output, weights, config, output_mode, 1, stream);
}

mx::array run_prefill_decode_output(
    const SessionModelWeights& weights,
    const QwenConfig& config,
    const std::vector<std::uint32_t>& prefix,
    const std::vector<std::uint32_t>& decode_tokens,
    const std::string& output_mode,
    mx::Stream stream) {
  auto cache = run_prefill_cache(weights, config, prefix, stream);
  std::size_t cache_seq_len = prefix.size();
  for (auto token : decode_tokens) {
    cache = run_decode_cache(weights, config, cache, cache_seq_len, token, stream);
    ++cache_seq_len;
  }
  return select_session_output(cache.output, weights, config, output_mode, 1, stream);
}

SessionBenchRecord run_session_bench(
    std::string mode,
    const SessionOptions& options,
    const QwenConfig& config,
    const std::string& shape_string,
    std::pair<double, double> output_checksum,
    const std::function<std::vector<mx::array>()>& run_once) {
  for (std::size_t index = 0; index < options.warmup; ++index) {
    auto outputs = run_once();
    mx::eval(outputs);
    mx::synchronize();
    volatile auto output_size = total_size(outputs);
    (void)output_size;
  }

  std::vector<double> samples_us;
  samples_us.reserve(options.iters);
  for (std::size_t index = 0; index < options.iters; ++index) {
    const auto started = std::chrono::steady_clock::now();
    auto outputs = run_once();
    mx::eval(outputs);
    mx::synchronize();
    const auto elapsed = std::chrono::steady_clock::now() - started;
    volatile auto output_size = total_size(outputs);
    (void)output_size;
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(elapsed).count());
  }

  return {
      std::move(mode),
      shape_string,
      options.full_layer,
      options.seq_len,
      options.decode_len,
      options.max_seq_len,
      options.output_mode,
      options.warmup,
      options.iters,
      calculate_stats(std::move(samples_us)),
      output_checksum.first,
      output_checksum.second,
  };
}

SessionBenchRecord run_session_decode_bench(
    const SessionModelWeights& weights,
    const QwenConfig& config,
    const SessionOptions& options,
    const std::string& shape_string,
    const std::vector<std::uint32_t>& prefix,
    std::uint32_t decode_token,
    mx::Stream stream) {
  const auto output_checksum = checksum(
      run_decode_output_after_prefill(
          weights, config, prefix, decode_token, options.output_mode, stream),
      stream);

  for (std::size_t index = 0; index < options.warmup; ++index) {
    auto output = run_decode_output_after_prefill(
        weights, config, prefix, decode_token, options.output_mode, stream);
    mx::eval(output);
    mx::synchronize(stream);
    volatile auto output_size = output.size();
    (void)output_size;
  }

  std::vector<double> samples_us;
  samples_us.reserve(options.iters);
  for (std::size_t index = 0; index < options.iters; ++index) {
    auto cache = run_prefill_cache(weights, config, prefix, stream);
    mx::eval(std::vector<mx::array>{cache.output, cache.k_cache, cache.v_cache});
    mx::synchronize(stream);
    const auto started = std::chrono::steady_clock::now();
    auto decoded =
        run_decode_cache(weights, config, cache, prefix.size(), decode_token, stream);
    auto output = select_session_output(
        decoded.output, weights, config, options.output_mode, 1, stream);
    mx::eval(output);
    mx::synchronize(stream);
    const auto elapsed = std::chrono::steady_clock::now() - started;
    volatile auto output_size = output.size();
    (void)output_size;
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(elapsed).count());
  }

  return {
      "session_decode",
      shape_string,
      options.full_layer,
      options.seq_len,
      options.decode_len,
      options.max_seq_len,
      options.output_mode,
      options.warmup,
      options.iters,
      calculate_stats(std::move(samples_us)),
      output_checksum.first,
      output_checksum.second,
  };
}

std::vector<SessionBenchRecord> run_full_session_benchmarks(
    const SessionModelWeights& weights,
    const QwenConfig& config,
    const SessionOptions& options,
    const std::string& shape_string,
    const std::vector<std::uint32_t>& prefix,
    const std::vector<std::uint32_t>& decode_tokens,
    mx::Stream stream) {
  std::vector<SessionBenchRecord> records;
  const auto prefill_checksum = checksum(
      run_prefill_output(weights, config, prefix, options.output_mode, stream),
      stream);
  records.push_back(run_session_bench(
      "stateless_prefill",
      options,
      config,
      shape_string,
      prefill_checksum,
      [&]() {
        return std::vector<mx::array>{
            run_prefill_output(weights, config, prefix, options.output_mode, stream)};
      }));
  records.push_back(run_session_bench(
      "session_batched_prefill",
      options,
      config,
      shape_string,
      prefill_checksum,
      [&]() {
        return std::vector<mx::array>{
            run_prefill_output(weights, config, prefix, options.output_mode, stream)};
      }));
  records.push_back(run_session_decode_bench(
      weights,
      config,
      options,
      shape_string,
      prefix,
      decode_tokens.front(),
      stream));
  const auto prefill_decode_checksum = checksum(
      run_prefill_decode_output(
          weights, config, prefix, decode_tokens, options.output_mode, stream),
      stream);
  records.push_back(run_session_bench(
      "session_prefill_decode",
      options,
      config,
      shape_string,
      prefill_decode_checksum,
      [&]() {
        return std::vector<mx::array>{run_prefill_decode_output(
            weights, config, prefix, decode_tokens, options.output_mode, stream)};
      }));
  return records;
}

void print_session_json(const SessionBenchRecord& record) {
  std::cout << std::fixed << std::setprecision(6)
            << "{\"backend\":\"" << kBackend << "\""
            << ",\"op\":\"" << kSessionOp << "\""
            << ",\"mode\":\"" << record.mode << "\""
            << ",\"shape\":\"" << record.shape << "\""
            << ",\"full_layer\":" << record.full_layer
            << ",\"seq_len\":" << record.seq_len
            << ",\"decode_len\":" << record.decode_len
            << ",\"max_seq_len\":" << record.max_seq_len
            << ",\"output_mode\":\"" << record.output_mode << "\""
            << ",\"warmup\":" << record.warmup
            << ",\"iters\":" << record.iters
            << ",\"latency_us\":{\"mean\":" << record.latency.mean_us
            << ",\"min\":" << record.latency.min_us
            << ",\"p50\":" << record.latency.p50_us
            << ",\"p95\":" << record.latency.p95_us
            << ",\"max\":" << record.latency.max_us << "}"
            << ",\"gbps\":null,\"gflops\":null"
            << ",\"output_checksum\":" << record.output_checksum
            << ",\"output_abs_checksum\":" << record.output_abs_checksum
            << "}\n";
}

void print_session_line(const SessionBenchRecord& record) {
  std::cout << std::fixed << std::setprecision(3)
            << "backend=" << kBackend
            << " op=" << kSessionOp
            << " mode=" << record.mode
            << " shape=" << record.shape
            << " full_layer=" << record.full_layer
            << " seq_len=" << record.seq_len
            << " decode_len=" << record.decode_len
            << " max_seq_len=" << record.max_seq_len
            << " output_mode=" << record.output_mode
            << " warmup=" << record.warmup
            << " iters=" << record.iters
            << " mean_us=" << record.latency.mean_us
            << " min_us=" << record.latency.min_us
            << " p50_us=" << record.latency.p50_us
            << " p95_us=" << record.latency.p95_us
            << " max_us=" << record.latency.max_us
            << " gbps=null gflops=null"
            << " output_checksum=" << record.output_checksum
            << " output_abs_checksum=" << record.output_abs_checksum << "\n";
}

} // namespace

int main(int argc, char** argv) {
  try {
    SessionOptions options;
    if (!parse_session_options(argc, argv, &options)) {
      print_session_usage();
      return 2;
    }

    const auto device = mx::Device(mx::Device::gpu);
    mx::set_default_device(device);
    const auto stream = mx::new_stream(device);
    mx::set_default_stream(stream);

    const auto snapshot_dir = resolve_model_snapshot_dir(options.model_dir);
    const auto config = parse_qwen_config(snapshot_dir, options.full_layer);
    const auto weights =
        load_session_model_weights(snapshot_dir, options.full_layer, config, stream);
    const auto prefix = token_ids(options.seq_len, 1);
    const auto decode_tokens = token_ids(options.decode_len, 101);
    const auto shape_string = "seq=" + std::to_string(options.seq_len) +
        " decode=" + std::to_string(options.decode_len) +
        " max_seq=" + std::to_string(options.max_seq_len) +
        " full" + std::to_string(options.full_layer) +
        " output=" + options.output_mode;
    const auto records = run_full_session_benchmarks(
        weights, config, options, shape_string, prefix, decode_tokens, stream);

    if (options.format == "json") {
      for (const auto& record : records) {
        print_session_json(record);
      }
    } else {
      for (const auto& record : records) {
        print_session_line(record);
      }
    }
  } catch (const std::exception& error) {
    std::cerr << "mlxcpp_full_session_bench failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
