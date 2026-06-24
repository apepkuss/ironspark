#include <algorithm>
#include <optional>
#include <variant>

#define IRONSPARK_MLXCPP_FULL_ATTENTION_NO_MAIN
#include "mlxcpp_full_attention_layer_bench.cc"

namespace {

constexpr std::string_view kMixedSessionOp = "qwen_mixed_session";

struct MixedSessionOptions {
  std::string model_dir;
  std::size_t layer_count = 4;
  std::size_t seq_len = 2;
  std::size_t decode_len = 1;
  std::size_t max_seq_len = 8;
  std::size_t warmup = 10;
  std::size_t iters = 100;
  std::string output_mode = "hidden";
  std::vector<std::string> modes = {
      "stateless_prefill",
      "session_batched_prefill",
      "session_decode",
      "session_prefill_decode",
  };
  std::string format = "line";
};

struct LinearConfig {
  std::size_t key_head_dim;
  std::size_t value_head_dim;
  std::size_t num_key_heads;
  std::size_t num_value_heads;
  std::size_t conv_kernel_dim;

  std::size_t key_features() const {
    return num_key_heads * key_head_dim;
  }

  std::size_t value_features() const {
    return num_value_heads * value_head_dim;
  }

  std::size_t qkv_features() const {
    return key_features() * 2 + value_features();
  }
};

struct MixedConfig {
  QwenConfig full;
  LinearConfig linear;
  std::vector<std::string> layer_types;
};

struct LinearLayerWeights {
  Q4Weight in_proj_qkv;
  Q4Weight in_proj_z;
  Q4Weight in_proj_a;
  Q4Weight in_proj_b;
  Q4Weight out_proj;
  Q4Weight mlp_gate_proj;
  Q4Weight mlp_up_proj;
  Q4Weight mlp_down_proj;
  DenseWeight input_layernorm_weight;
  DenseWeight post_attention_layernorm_weight;
  DenseWeight a_log;
  DenseWeight conv1d_weight;
  DenseWeight dt_bias;
  DenseWeight linear_attn_norm_weight;
};

struct MixedLayerWeights {
  std::string kind;
  std::variant<LayerWeights, LinearLayerWeights> weights;
};

struct MixedSessionModelWeights {
  Q4Weight embed_tokens;
  std::vector<MixedLayerWeights> layers;
  DenseWeight norm_weight;
};

struct LinearCache {
  mx::array recurrent_state;
  mx::array conv_history;
  std::size_t history_len;
};

struct MixedFullCache {
  mx::array output;
  mx::array k_cache;
  mx::array v_cache;
};

struct MixedLayerCache {
  std::variant<MixedFullCache, LinearCache> cache;
};

struct MixedSessionRecord {
  std::string mode;
  std::string shape;
  std::size_t layer_count;
  std::string layer_plan;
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

void print_mixed_session_usage() {
  std::cout
      << "usage: mlxcpp_mixed_session_bench --model-dir PATH "
      << "[--layer-count N] [--seq-len N] [--decode-len N] "
      << "[--max-seq-len N] [--output-mode hidden|last-logits|logits] "
      << "[--mode MODE[,MODE...]] [--warmup N] [--iters N] "
      << "[--format line|json]\n";
}

bool parse_mixed_output_mode(const std::string& value, std::string* output) {
  if (value != "hidden" && value != "last-logits" && value != "logits") {
    std::cerr << "output-mode must be hidden, last-logits, or logits\n";
    return false;
  }
  *output = value;
  return true;
}

bool is_mixed_session_mode(const std::string& value) {
  return value == "stateless_prefill" ||
      value == "session_batched_prefill" ||
      value == "session_decode" ||
      value == "session_prefill_decode";
}

std::string trim_copy(const std::string& value) {
  const auto start = value.find_first_not_of(" \t\n\r");
  if (start == std::string::npos) {
    return "";
  }
  const auto end = value.find_last_not_of(" \t\n\r");
  return value.substr(start, end - start + 1);
}

bool parse_mixed_session_modes(
    const std::string& value,
    std::vector<std::string>* modes) {
  std::vector<std::string> parsed;
  std::size_t start = 0;
  while (start <= value.size()) {
    const auto end = value.find(',', start);
    const auto token = trim_copy(value.substr(
        start, end == std::string::npos ? std::string::npos : end - start));
    if (!token.empty()) {
      if (!is_mixed_session_mode(token)) {
        std::cerr << "unknown mixed session mode " << token
                  << "; expected stateless_prefill, session_batched_prefill, "
                     "session_decode, or session_prefill_decode\n";
        return false;
      }
      parsed.push_back(token);
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  if (parsed.empty()) {
    std::cerr << "mixed session mode list must not be empty\n";
    return false;
  }
  *modes = std::move(parsed);
  return true;
}

bool mixed_session_mode_enabled(
    const MixedSessionOptions& options,
    const std::string& mode) {
  return std::find(options.modes.begin(), options.modes.end(), mode) !=
      options.modes.end();
}

bool parse_mixed_session_options(
    int argc,
    char** argv,
    MixedSessionOptions* options) {
  for (int index = 1; index < argc; ++index) {
    const std::string arg = argv[index];
    std::string value;
    if (arg == "--help" || arg == "-h") {
      print_mixed_session_usage();
      std::exit(0);
    } else if (arg == "--model-dir") {
      if (!next_value(argc, argv, &index, "--model-dir", &value)) {
        return false;
      }
      options->model_dir = value;
    } else if (arg == "--layer-count") {
      if (!next_value(argc, argv, &index, "--layer-count", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value() || *parsed == 0) {
        std::cerr << "layer-count must be a positive integer\n";
        return false;
      }
      options->layer_count = *parsed;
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
          !parse_mixed_output_mode(value, &options->output_mode)) {
        return false;
      }
    } else if (arg == "--mode") {
      if (!next_value(argc, argv, &index, "--mode", &value) ||
          !parse_mixed_session_modes(value, &options->modes)) {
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
      std::cerr << "unknown mlxcpp_mixed_session_bench argument " << arg << "\n";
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

MixedConfig parse_mixed_qwen_config(
    const fs::path& snapshot_dir,
    std::size_t layer_count) {
  const auto json = read_text_file(snapshot_dir / "config.json");
  const auto num_hidden_layers = parse_json_usize(json, "num_hidden_layers");
  if (layer_count > num_hidden_layers) {
    throw std::runtime_error("layer-count exceeds num_hidden_layers");
  }

  const auto head_dim = parse_json_usize(json, "head_dim");
  const auto partial_rotary_factor = parse_json_float(json, "partial_rotary_factor");
  const auto rotary_dim_f = static_cast<float>(head_dim) * partial_rotary_factor;
  const auto rotary_dim = static_cast<std::size_t>(std::lround(rotary_dim_f));
  if (rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0) {
    throw std::runtime_error("invalid rotary_dim derived from config");
  }

  std::vector<std::string> layer_types;
  layer_types.reserve(layer_count);
  for (std::size_t index = 0; index < layer_count; ++index) {
    const auto layer_type = parse_layer_type(json, index);
    if (layer_type != "linear_attention" && layer_type != "full_attention") {
      throw std::runtime_error("unsupported layer type " + layer_type);
    }
    layer_types.push_back(layer_type);
  }

  return {
      {
          parse_json_usize(json, "hidden_size"),
          parse_json_usize(json, "intermediate_size"),
          head_dim,
          parse_json_usize(json, "num_attention_heads"),
          parse_json_usize(json, "num_key_value_heads"),
          rotary_dim,
          parse_json_usize(json, "group_size"),
          parse_json_usize(json, "bits"),
          parse_json_float(json, "rms_norm_eps"),
          parse_json_float(json, "rope_theta"),
      },
      {
          parse_json_usize(json, "linear_key_head_dim"),
          parse_json_usize(json, "linear_value_head_dim"),
          parse_json_usize(json, "linear_num_key_heads"),
          parse_json_usize(json, "linear_num_value_heads"),
          parse_json_usize(json, "linear_conv_kernel_dim"),
      },
      std::move(layer_types),
  };
}

LinearLayerWeights load_linear_layer_weights(
    const fs::path& snapshot_dir,
    std::size_t layer,
    const QwenConfig& config,
    mx::Stream stream) {
  const auto prefix =
      "language_model.model.layers." + std::to_string(layer);
  return {
      load_q4_weight(snapshot_dir, prefix + ".linear_attn.in_proj_qkv", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".linear_attn.in_proj_z", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".linear_attn.in_proj_a", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".linear_attn.in_proj_b", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".linear_attn.out_proj", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".mlp.gate_proj", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".mlp.up_proj", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".mlp.down_proj", config, stream),
      load_dense_weight(snapshot_dir, prefix + ".input_layernorm.weight", stream),
      load_dense_weight(snapshot_dir, prefix + ".post_attention_layernorm.weight", stream),
      load_dense_weight(snapshot_dir, prefix + ".linear_attn.A_log", stream),
      load_dense_weight(snapshot_dir, prefix + ".linear_attn.conv1d.weight", stream),
      load_dense_weight(snapshot_dir, prefix + ".linear_attn.dt_bias", stream),
      load_dense_weight(snapshot_dir, prefix + ".linear_attn.norm.weight", stream),
  };
}

MixedSessionModelWeights load_mixed_session_model_weights(
    const fs::path& snapshot_dir,
    const MixedConfig& config,
    mx::Stream stream) {
  std::vector<MixedLayerWeights> layers;
  layers.reserve(config.layer_types.size());
  for (std::size_t index = 0; index < config.layer_types.size(); ++index) {
    if (config.layer_types[index] == "full_attention") {
      layers.push_back({
          "full",
          load_layer_weights(snapshot_dir, index, config.full, stream),
      });
    } else {
      layers.push_back({
          "linear",
          load_linear_layer_weights(snapshot_dir, index, config.full, stream),
      });
    }
  }
  return {
      load_q4_weight(
          snapshot_dir,
          "language_model.model.embed_tokens",
          config.full,
          stream),
      std::move(layers),
      load_dense_weight(snapshot_dir, "language_model.model.norm.weight", stream),
  };
}

std::string layer_plan(const MixedSessionModelWeights& weights) {
  std::ostringstream out;
  for (std::size_t index = 0; index < weights.layers.size(); ++index) {
    if (index > 0) {
      out << ",";
    }
    out << weights.layers[index].kind;
  }
  return out.str();
}

std::vector<std::uint32_t> mixed_token_ids(std::size_t len, std::uint32_t start) {
  std::vector<std::uint32_t> ids;
  ids.reserve(len);
  for (std::size_t index = 0; index < len; ++index) {
    ids.push_back(start + static_cast<std::uint32_t>(index));
  }
  return ids;
}

mx::array mixed_indices_array(const std::vector<std::uint32_t>& ids, mx::Stream stream) {
  auto indices = mx::array(ids.begin(), shape({ids.size()}), mx::uint32);
  return mx::copy(indices, stream);
}

mx::array dequantize_mixed_q4_weight(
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

mx::array embed_mixed_tokens(
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    const std::vector<std::uint32_t>& ids,
    mx::Stream stream) {
  auto embedding = dequantize_mixed_q4_weight(weights.embed_tokens, config.full, stream);
  auto indices = mixed_indices_array(ids, stream);
  return mx::take(embedding, indices, 0, stream);
}

mx::array mixed_last_hidden_row(
    const mx::array& hidden,
    std::size_t seq_len,
    mx::Stream stream) {
  const std::vector<std::uint32_t> index{static_cast<std::uint32_t>(seq_len - 1)};
  return mx::take(hidden, mixed_indices_array(index, stream), 0, stream);
}

mx::array mixed_tied_logits(
    const mx::array& hidden,
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    mx::Stream stream) {
  return q4_linear(hidden, weights.embed_tokens, config.full, stream);
}

mx::array silu_array(const mx::array& input, mx::Stream stream) {
  return mx::multiply(input, mx::sigmoid(input, stream), stream);
}

mx::array softplus_array(const mx::array& input, mx::Stream stream) {
  return mx::logaddexp(input, mx::array(0.0f), stream);
}

mx::array slice_row(
    const mx::array& input,
    std::size_t row,
    std::size_t features,
    mx::Stream stream) {
  return mx::reshape(
      mx::slice(input, shape({row, 0}), shape({row + 1, features}), stream),
      shape({features}),
      stream);
}

mx::array slice_rows(
    const mx::array& input,
    std::size_t start,
    std::size_t stop,
    std::size_t features,
    mx::Stream stream) {
  return mx::slice(input, shape({start, 0}), shape({stop, features}), stream);
}

mx::array slice_linear_columns(
    const mx::array& input,
    std::size_t seq_len,
    std::size_t start,
    std::size_t stop,
    mx::Stream stream) {
  return mx::slice(input, shape({0, start}), shape({seq_len, stop}), stream);
}

mx::array conv_weight_column(
    const DenseWeight& weight,
    std::size_t channels,
    std::size_t kernel_index,
    mx::Stream stream) {
  return mx::reshape(
      mx::slice(
          weight.values,
          shape({0, kernel_index, 0}),
          shape({channels, kernel_index + 1, 1}),
          stream),
      shape({channels}),
      stream);
}

mx::array linear_depthwise_conv1d_silu(
    const mx::array& qkv,
    const DenseWeight& weight,
    const LinearConfig& config,
    std::size_t seq_len,
    mx::Stream stream) {
  std::vector<mx::array> rows;
  rows.reserve(seq_len);
  const auto channels = config.qkv_features();
  for (std::size_t token = 0; token < seq_len; ++token) {
    auto sum = mx::zeros(shape({channels}), mx::float32, stream);
    for (std::size_t kernel_index = 0; kernel_index < config.conv_kernel_dim; ++kernel_index) {
      const auto conv_input_index = token + kernel_index;
      if (conv_input_index + 1 < config.conv_kernel_dim) {
        continue;
      }
      const auto source_token = conv_input_index + 1 - config.conv_kernel_dim;
      if (source_token >= seq_len) {
        continue;
      }
      const auto source = slice_row(qkv, source_token, channels, stream);
      const auto weight_row = conv_weight_column(weight, channels, kernel_index, stream);
      sum = mx::add(sum, mx::multiply(source, weight_row, stream), stream);
    }
    rows.push_back(mx::reshape(silu_array(sum, stream), shape({1, channels}), stream));
  }
  return mx::concatenate(rows, 0, stream);
}

mx::array linear_decode_conv1d_silu(
    const mx::array& qkv,
    const LinearCache& cache,
    const DenseWeight& weight,
    const LinearConfig& config,
    mx::Stream stream) {
  const auto channels = config.qkv_features();
  auto sum = mx::zeros(shape({channels}), mx::float32, stream);
  for (std::size_t kernel_index = 0; kernel_index < config.conv_kernel_dim; ++kernel_index) {
    const auto lag = config.conv_kernel_dim - 1 - kernel_index;
    mx::array source = mx::zeros(shape({channels}), mx::float32, stream);
    bool has_source = true;
    if (lag == 0) {
      source = mx::reshape(qkv, shape({channels}), stream);
    } else if (lag <= cache.history_len) {
      source = slice_row(cache.conv_history, cache.history_len - lag, channels, stream);
    } else {
      has_source = false;
    }
    if (has_source) {
      const auto weight_row = conv_weight_column(weight, channels, kernel_index, stream);
      sum = mx::add(sum, mx::multiply(source, weight_row, stream), stream);
    }
  }
  return mx::reshape(silu_array(sum, stream), shape({1, channels}), stream);
}

std::vector<std::uint32_t> key_head_indices(const LinearConfig& config) {
  const auto repeat = config.num_value_heads / config.num_key_heads;
  std::vector<std::uint32_t> indices;
  indices.reserve(config.num_value_heads);
  for (std::size_t value_head = 0; value_head < config.num_value_heads; ++value_head) {
    indices.push_back(static_cast<std::uint32_t>(value_head / repeat));
  }
  return indices;
}

mx::array value_head_gate(
    const mx::array& gate,
    const LinearConfig& config,
    std::size_t token,
    mx::Stream stream) {
  return slice_row(gate, token, config.num_value_heads, stream);
}

std::tuple<mx::array, mx::array, mx::array> split_linear_qkv(
    const mx::array& conv_out,
    const LinearConfig& config,
    std::size_t seq_len,
    mx::Stream stream) {
  const auto key_features = config.key_features();
  const auto value_features = config.value_features();
  auto q = slice_linear_columns(conv_out, seq_len, 0, key_features, stream);
  auto k = slice_linear_columns(conv_out, seq_len, key_features, key_features * 2, stream);
  auto v = slice_linear_columns(
      conv_out,
      seq_len,
      key_features * 2,
      key_features * 2 + value_features,
      stream);
  return {
      mx::reshape(q, shape({seq_len * config.num_key_heads, config.key_head_dim}), stream),
      mx::reshape(k, shape({seq_len * config.num_key_heads, config.key_head_dim}), stream),
      mx::reshape(v, shape({seq_len * config.num_value_heads, config.value_head_dim}), stream),
  };
}

mx::array q_norm_scale(const LinearConfig& config, mx::Stream stream) {
  const auto inv_scale = 1.0f / std::sqrt(static_cast<float>(config.key_head_dim));
  return mx::array(inv_scale * inv_scale, mx::float32);
}

mx::array k_norm_scale(const LinearConfig& config, mx::Stream stream) {
  const auto inv_scale = 1.0f / std::sqrt(static_cast<float>(config.key_head_dim));
  return mx::array(inv_scale, mx::float32);
}

std::pair<mx::array, mx::array> linear_qk_norms(
    const mx::array& q,
    const mx::array& k,
    const LinearConfig& config,
    mx::Stream stream) {
  return {
      mx::multiply(rms_norm(q, DenseWeight{mx::ones(shape({config.key_head_dim}), stream)}, 1.0e-6f, stream), q_norm_scale(config, stream), stream),
      mx::multiply(rms_norm(k, DenseWeight{mx::ones(shape({config.key_head_dim}), stream)}, 1.0e-6f, stream), k_norm_scale(config, stream), stream),
  };
}

mx::array linear_gated_delta_scan(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    const mx::array& a,
    const mx::array& b,
    const LinearLayerWeights& weights,
    const LinearConfig& config,
    std::size_t seq_len,
    LinearCache* cache,
    mx::Stream stream) {
  auto state = cache->recurrent_state;
  const auto indices = mixed_indices_array(key_head_indices(config), stream);
  std::vector<mx::array> outputs;
  outputs.reserve(seq_len);
  for (std::size_t token = 0; token < seq_len; ++token) {
    const auto q_token = mx::reshape(
        slice_rows(
            q,
            token * config.num_key_heads,
            (token + 1) * config.num_key_heads,
            config.key_head_dim,
            stream),
        shape({config.num_key_heads, config.key_head_dim}),
        stream);
    const auto k_token = mx::reshape(
        slice_rows(
            k,
            token * config.num_key_heads,
            (token + 1) * config.num_key_heads,
            config.key_head_dim,
            stream),
        shape({config.num_key_heads, config.key_head_dim}),
        stream);
    const auto v_token = mx::reshape(
        slice_rows(
            v,
            token * config.num_value_heads,
            (token + 1) * config.num_value_heads,
            config.value_head_dim,
            stream),
        shape({config.num_value_heads, config.value_head_dim}),
        stream);
    const auto k_per_value = mx::take(k_token, indices, 0, stream);
    const auto q_per_value = mx::take(q_token, indices, 0, stream);
    const auto a_token = value_head_gate(a, config, token, stream);
    const auto b_token = value_head_gate(b, config, token, stream);
    const auto g = mx::exp(
        mx::negative(
            mx::multiply(
                mx::exp(weights.a_log.values, stream),
                softplus_array(mx::add(a_token, weights.dt_bias.values, stream), stream),
                stream),
            stream),
        stream);
    const auto beta = mx::sigmoid(b_token, stream);
    state = mx::multiply(
        state,
        mx::expand_dims(mx::expand_dims(g, 1, stream), 2, stream),
        stream);
    const auto kv_mem = mx::sum(
        mx::multiply(
            state,
            mx::expand_dims(k_per_value, 1, stream),
            stream),
        2,
        false,
        stream);
    const auto delta = mx::multiply(
        mx::subtract(v_token, kv_mem, stream),
        mx::expand_dims(beta, 1, stream),
        stream);
    state = mx::add(
        state,
        mx::multiply(
            mx::expand_dims(delta, 2, stream),
            mx::expand_dims(k_per_value, 1, stream),
            stream),
        stream);
    const auto y = mx::sum(
        mx::multiply(
            state,
            mx::expand_dims(q_per_value, 1, stream),
            stream),
        2,
        false,
        stream);
    outputs.push_back(y);
  }
  cache->recurrent_state = state;
  return mx::concatenate(outputs, 0, stream);
}

LinearCache make_linear_cache(
    const LinearConfig& config,
    std::size_t max_seq_len,
    mx::Stream stream) {
  (void)max_seq_len;
  return {
      mx::zeros(
          shape({config.num_value_heads, config.value_head_dim, config.key_head_dim}),
          mx::float32,
          stream),
      mx::zeros(
          shape({config.conv_kernel_dim - 1, config.qkv_features()}),
          mx::float32,
          stream),
      0,
  };
}

void hydrate_linear_history(
    LinearCache* cache,
    const mx::array& qkv,
    const LinearConfig& config,
    std::size_t seq_len,
    mx::Stream stream) {
  const auto history_capacity = config.conv_kernel_dim - 1;
  const auto history_len = std::min(seq_len, history_capacity);
  if (history_len > 0) {
    cache->conv_history = slice_rows(
        qkv,
        seq_len - history_len,
        seq_len,
        config.qkv_features(),
        stream);
  }
  cache->history_len = history_len;
}

void append_linear_history(
    LinearCache* cache,
    const mx::array& qkv,
    const LinearConfig& config,
    mx::Stream stream) {
  const auto history_capacity = config.conv_kernel_dim - 1;
  auto current = mx::reshape(qkv, shape({1, config.qkv_features()}), stream);
  if (history_capacity == 0) {
    cache->history_len = 0;
    return;
  }
  if (cache->history_len == 0) {
    cache->conv_history = current;
    cache->history_len = 1;
    return;
  }
  auto history = cache->conv_history;
  if (cache->history_len >= history_capacity) {
    history = slice_rows(
        history,
        cache->history_len + 1 - history_capacity,
        cache->history_len,
        config.qkv_features(),
        stream);
    cache->history_len = history_capacity - 1;
  }
  cache->conv_history = mx::concatenate({history, current}, 0, stream);
  cache->history_len += 1;
}

mx::array linear_block_prefill(
    const mx::array& input,
    const LinearLayerWeights& weights,
    const MixedConfig& config,
    std::size_t seq_len,
    LinearCache* cache,
    mx::Stream stream) {
  auto attention_input =
      rms_norm(input, weights.input_layernorm_weight, config.full.rms_norm_eps, stream);
  auto qkv = q4_linear(attention_input, weights.in_proj_qkv, config.full, stream);
  auto z = q4_linear(attention_input, weights.in_proj_z, config.full, stream);
  auto a = q4_linear(attention_input, weights.in_proj_a, config.full, stream);
  auto b = q4_linear(attention_input, weights.in_proj_b, config.full, stream);
  auto conv_out =
      linear_depthwise_conv1d_silu(qkv, weights.conv1d_weight, config.linear, seq_len, stream);
  auto [q_raw, k_raw, v] = split_linear_qkv(conv_out, config.linear, seq_len, stream);
  auto [q, k] = linear_qk_norms(q_raw, k_raw, config.linear, stream);
  auto y = linear_gated_delta_scan(
      q, k, v, a, b, weights, config.linear, seq_len, cache, stream);
  hydrate_linear_history(cache, qkv, config.linear, seq_len, stream);
  auto normed =
      rms_norm(y, weights.linear_attn_norm_weight, config.full.rms_norm_eps, stream);
  auto z_heads = mx::reshape(
      z,
      shape({seq_len * config.linear.num_value_heads, config.linear.value_head_dim}),
      stream);
  auto gated = mx::reshape(
      mx::multiply(silu_array(z_heads, stream), normed, stream),
      shape({seq_len, config.linear.value_features()}),
      stream);
  auto attention = q4_linear(gated, weights.out_proj, config.full, stream);
  auto attention_residual = mx::add(input, attention, stream);
  auto mlp_input =
      rms_norm(attention_residual, weights.post_attention_layernorm_weight, config.full.rms_norm_eps, stream);
  auto gate = q4_linear(mlp_input, weights.mlp_gate_proj, config.full, stream);
  auto up = q4_linear(mlp_input, weights.mlp_up_proj, config.full, stream);
  auto activated = silu_mul(gate, up, stream);
  auto mlp = q4_linear(activated, weights.mlp_down_proj, config.full, stream);
  return mx::add(attention_residual, mlp, stream);
}

mx::array linear_block_decode(
    const mx::array& input,
    const LinearLayerWeights& weights,
    const MixedConfig& config,
    LinearCache* cache,
    mx::Stream stream) {
  auto attention_input =
      rms_norm(input, weights.input_layernorm_weight, config.full.rms_norm_eps, stream);
  auto qkv = q4_linear(attention_input, weights.in_proj_qkv, config.full, stream);
  auto z = q4_linear(attention_input, weights.in_proj_z, config.full, stream);
  auto a = q4_linear(attention_input, weights.in_proj_a, config.full, stream);
  auto b = q4_linear(attention_input, weights.in_proj_b, config.full, stream);
  auto conv_out = linear_decode_conv1d_silu(qkv, *cache, weights.conv1d_weight, config.linear, stream);
  append_linear_history(cache, qkv, config.linear, stream);
  auto [q_raw, k_raw, v] = split_linear_qkv(conv_out, config.linear, 1, stream);
  auto [q, k] = linear_qk_norms(q_raw, k_raw, config.linear, stream);
  auto y = linear_gated_delta_scan(q, k, v, a, b, weights, config.linear, 1, cache, stream);
  auto normed =
      rms_norm(y, weights.linear_attn_norm_weight, config.full.rms_norm_eps, stream);
  auto z_heads =
      mx::reshape(z, shape({config.linear.num_value_heads, config.linear.value_head_dim}), stream);
  auto gated = mx::reshape(
      mx::multiply(silu_array(z_heads, stream), normed, stream),
      shape({1, config.linear.value_features()}),
      stream);
  auto attention = q4_linear(gated, weights.out_proj, config.full, stream);
  auto attention_residual = mx::add(input, attention, stream);
  auto mlp_input =
      rms_norm(attention_residual, weights.post_attention_layernorm_weight, config.full.rms_norm_eps, stream);
  auto gate = q4_linear(mlp_input, weights.mlp_gate_proj, config.full, stream);
  auto up = q4_linear(mlp_input, weights.mlp_up_proj, config.full, stream);
  auto activated = silu_mul(gate, up, stream);
  auto mlp = q4_linear(activated, weights.mlp_down_proj, config.full, stream);
  return mx::add(attention_residual, mlp, stream);
}

mx::array mixed_apply_rope_with_offset(
    const mx::array& input,
    std::size_t seq_len,
    std::size_t heads,
    const QwenConfig& config,
    std::size_t offset,
    mx::Stream stream) {
  auto heads_input =
      to_attention_heads(input, seq_len, heads, config.head_dim, stream);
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

mx::array mixed_attention_context_from_heads(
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
      context_heads,
      q_seq_len,
      config.num_attention_heads,
      config.head_dim,
      stream);
}

MixedFullCache mixed_full_block_prefill_with_cache(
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

  auto q_rope = mixed_apply_rope_with_offset(
      q, seq_len, config.num_attention_heads, config, 0, stream);
  auto k_rope = mixed_apply_rope_with_offset(
      k, seq_len, config.num_key_value_heads, config, 0, stream);
  auto v_heads =
      to_attention_heads(v, seq_len, config.num_key_value_heads, config.head_dim, stream);
  auto context = mixed_attention_context_from_heads(
      q_rope, k_rope, v_heads, config, seq_len, "causal", stream);
  auto gated_context =
      gated_attention_context(q_gate, context, config, seq_len, stream);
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

MixedFullCache mixed_full_block_decode_with_cache(
    const mx::array& input,
    const LayerWeights& weights,
    const QwenConfig& config,
    const MixedFullCache& cache,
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

  auto q_rope = mixed_apply_rope_with_offset(
      q, 1, config.num_attention_heads, config, cache_seq_len, stream);
  auto k_rope = mixed_apply_rope_with_offset(
      k, 1, config.num_key_value_heads, config, cache_seq_len, stream);
  auto v_heads =
      to_attention_heads(v, 1, config.num_key_value_heads, config.head_dim, stream);
  auto k_cache = mx::concatenate({cache.k_cache, k_rope}, 2, stream);
  auto v_cache = mx::concatenate({cache.v_cache, v_heads}, 2, stream);
  auto context = mixed_attention_context_from_heads(
      q_rope, k_cache, v_cache, config, 1, "", stream);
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

std::vector<MixedLayerCache> create_mixed_caches(
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    std::size_t max_seq_len,
    mx::Stream stream) {
  std::vector<MixedLayerCache> caches;
  caches.reserve(weights.layers.size());
  for (const auto& layer : weights.layers) {
    if (layer.kind == "full") {
      caches.push_back(
          {MixedFullCache{mx::array(0.0f), mx::array(0.0f), mx::array(0.0f)}});
    } else {
      caches.push_back({make_linear_cache(config.linear, max_seq_len, stream)});
    }
  }
  return caches;
}

mx::array mixed_model_prefill_hidden(
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    const std::vector<std::uint32_t>& prefix,
    std::vector<MixedLayerCache>* caches,
    mx::Stream stream) {
  auto hidden = embed_mixed_tokens(weights, config, prefix, stream);
  for (std::size_t index = 0; index < weights.layers.size(); ++index) {
    const auto& layer = weights.layers[index];
    auto& cache = (*caches)[index];
    if (layer.kind == "full") {
      auto full_cache = mixed_full_block_prefill_with_cache(
          hidden,
          std::get<LayerWeights>(layer.weights),
          config.full,
          prefix.size(),
          stream);
      hidden = full_cache.output;
      cache.cache = full_cache;
    } else {
      auto* linear_cache = &std::get<LinearCache>(cache.cache);
      hidden = linear_block_prefill(
          hidden,
          std::get<LinearLayerWeights>(layer.weights),
          config,
          prefix.size(),
          linear_cache,
          stream);
    }
  }
  return rms_norm(hidden, weights.norm_weight, config.full.rms_norm_eps, stream);
}

mx::array mixed_model_decode_hidden(
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    const std::vector<std::uint32_t>& token,
    std::vector<MixedLayerCache>* caches,
    std::size_t decoded_len,
    mx::Stream stream) {
  auto hidden = embed_mixed_tokens(weights, config, token, stream);
  for (std::size_t index = 0; index < weights.layers.size(); ++index) {
    const auto& layer = weights.layers[index];
    auto& cache = (*caches)[index];
    if (layer.kind == "full") {
      auto full_cache = mixed_full_block_decode_with_cache(
          hidden,
          std::get<LayerWeights>(layer.weights),
          config.full,
          std::get<MixedFullCache>(cache.cache),
          decoded_len,
          stream);
      hidden = full_cache.output;
      cache.cache = full_cache;
    } else {
      auto* linear_cache = &std::get<LinearCache>(cache.cache);
      hidden = linear_block_decode(
          hidden,
          std::get<LinearLayerWeights>(layer.weights),
          config,
          linear_cache,
          stream);
    }
  }
  return rms_norm(hidden, weights.norm_weight, config.full.rms_norm_eps, stream);
}

mx::array select_mixed_output(
    const mx::array& hidden,
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    const std::string& output_mode,
    std::size_t seq_len,
    mx::Stream stream) {
  if (output_mode == "hidden") {
    return hidden;
  }
  if (output_mode == "last-logits") {
    return mixed_tied_logits(
        mixed_last_hidden_row(hidden, seq_len, stream), weights, config, stream);
  }
  return mixed_tied_logits(hidden, weights, config, stream);
}

mx::array run_mixed_prefill_output(
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    const MixedSessionOptions& options,
    const std::vector<std::uint32_t>& prefix,
    mx::Stream stream) {
  auto caches = create_mixed_caches(weights, config, options.max_seq_len, stream);
  auto hidden = mixed_model_prefill_hidden(weights, config, prefix, &caches, stream);
  return select_mixed_output(hidden, weights, config, options.output_mode, prefix.size(), stream);
}

mx::array run_mixed_decode_after_prefill_output(
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    const MixedSessionOptions& options,
    const std::vector<std::uint32_t>& prefix,
    std::uint32_t decode_token,
    mx::Stream stream) {
  auto caches = create_mixed_caches(weights, config, options.max_seq_len, stream);
  auto hidden = mixed_model_prefill_hidden(weights, config, prefix, &caches, stream);
  mx::eval(hidden);
  mx::synchronize(stream);
  hidden = mixed_model_decode_hidden(
      weights, config, std::vector<std::uint32_t>{decode_token}, &caches, prefix.size(), stream);
  return select_mixed_output(hidden, weights, config, options.output_mode, 1, stream);
}

mx::array run_mixed_prefill_decode_output(
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    const MixedSessionOptions& options,
    const std::vector<std::uint32_t>& prefix,
    const std::vector<std::uint32_t>& decode_tokens,
    mx::Stream stream) {
  auto caches = create_mixed_caches(weights, config, options.max_seq_len, stream);
  auto hidden = mixed_model_prefill_hidden(weights, config, prefix, &caches, stream);
  std::size_t decoded_len = prefix.size();
  for (auto token : decode_tokens) {
    hidden = mixed_model_decode_hidden(
        weights, config, std::vector<std::uint32_t>{token}, &caches, decoded_len, stream);
    ++decoded_len;
  }
  return select_mixed_output(hidden, weights, config, options.output_mode, 1, stream);
}

MixedSessionRecord run_mixed_session_bench(
    std::string mode,
    const MixedSessionOptions& options,
    const std::string& shape_string,
    const std::string& layer_plan,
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
      options.layer_count,
      layer_plan,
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

MixedSessionRecord run_mixed_session_decode_bench(
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    const MixedSessionOptions& options,
    const std::string& shape_string,
    const std::string& layer_plan,
    const std::vector<std::uint32_t>& prefix,
    std::uint32_t decode_token,
    mx::Stream stream) {
  const auto output_checksum = checksum(
      run_mixed_decode_after_prefill_output(
          weights, config, options, prefix, decode_token, stream),
      stream);

  for (std::size_t index = 0; index < options.warmup; ++index) {
    auto output = run_mixed_decode_after_prefill_output(
        weights, config, options, prefix, decode_token, stream);
    mx::eval(output);
    mx::synchronize(stream);
    volatile auto output_size = output.size();
    (void)output_size;
  }

  std::vector<double> samples_us;
  samples_us.reserve(options.iters);
  for (std::size_t index = 0; index < options.iters; ++index) {
    auto caches = create_mixed_caches(weights, config, options.max_seq_len, stream);
    auto hidden = mixed_model_prefill_hidden(weights, config, prefix, &caches, stream);
    mx::eval(hidden);
    mx::synchronize(stream);
    const auto started = std::chrono::steady_clock::now();
    hidden = mixed_model_decode_hidden(
        weights, config, std::vector<std::uint32_t>{decode_token}, &caches, prefix.size(), stream);
    auto output = select_mixed_output(hidden, weights, config, options.output_mode, 1, stream);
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
      options.layer_count,
      layer_plan,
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

std::vector<MixedSessionRecord> run_mixed_session_benchmarks(
    const MixedSessionModelWeights& weights,
    const MixedConfig& config,
    const MixedSessionOptions& options,
    const std::string& shape_string,
    const std::string& layer_plan,
    const std::vector<std::uint32_t>& prefix,
    const std::vector<std::uint32_t>& decode_tokens,
    mx::Stream stream) {
  std::vector<MixedSessionRecord> records;
  records.reserve(options.modes.size());
  std::optional<std::pair<double, double>> prefill_checksum;
  auto ensure_prefill_checksum = [&]() -> const std::pair<double, double>& {
    if (!prefill_checksum.has_value()) {
      prefill_checksum = checksum(
          run_mixed_prefill_output(weights, config, options, prefix, stream),
          stream);
    }
    return *prefill_checksum;
  };

  if (mixed_session_mode_enabled(options, "stateless_prefill")) {
    records.push_back(run_mixed_session_bench(
        "stateless_prefill",
        options,
        shape_string,
        layer_plan,
        ensure_prefill_checksum(),
        [&]() {
          return std::vector<mx::array>{
              run_mixed_prefill_output(weights, config, options, prefix, stream)};
        }));
  }
  if (mixed_session_mode_enabled(options, "session_batched_prefill")) {
    records.push_back(run_mixed_session_bench(
        "session_batched_prefill",
        options,
        shape_string,
        layer_plan,
        ensure_prefill_checksum(),
        [&]() {
          return std::vector<mx::array>{
              run_mixed_prefill_output(weights, config, options, prefix, stream)};
        }));
  }
  if (mixed_session_mode_enabled(options, "session_decode")) {
    records.push_back(run_mixed_session_decode_bench(
        weights,
        config,
        options,
        shape_string,
        layer_plan,
        prefix,
        decode_tokens.front(),
        stream));
  }
  if (mixed_session_mode_enabled(options, "session_prefill_decode")) {
    const auto prefill_decode_checksum = checksum(
        run_mixed_prefill_decode_output(
            weights, config, options, prefix, decode_tokens, stream),
        stream);
    records.push_back(run_mixed_session_bench(
        "session_prefill_decode",
        options,
        shape_string,
        layer_plan,
        prefill_decode_checksum,
        [&]() {
          return std::vector<mx::array>{run_mixed_prefill_decode_output(
              weights, config, options, prefix, decode_tokens, stream)};
        }));
  }
  return records;
}

void print_mixed_session_json(const MixedSessionRecord& record) {
  std::cout << std::fixed << std::setprecision(6)
            << "{\"backend\":\"" << kBackend << "\""
            << ",\"op\":\"" << kMixedSessionOp << "\""
            << ",\"mode\":\"" << record.mode << "\""
            << ",\"shape\":\"" << record.shape << "\""
            << ",\"layer_count\":" << record.layer_count
            << ",\"layer_plan\":\"" << record.layer_plan << "\""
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

void print_mixed_session_line(const MixedSessionRecord& record) {
  std::cout << std::fixed << std::setprecision(3)
            << "backend=" << kBackend
            << " op=" << kMixedSessionOp
            << " mode=" << record.mode
            << " shape=" << record.shape
            << " layer_count=" << record.layer_count
            << " layer_plan=" << record.layer_plan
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
            << " output_abs_checksum=" << record.output_abs_checksum
            << "\n";
}

} // namespace

int main(int argc, char** argv) {
  try {
    MixedSessionOptions options;
    if (!parse_mixed_session_options(argc, argv, &options)) {
      return 2;
    }
    const auto snapshot_dir = resolve_model_snapshot_dir(options.model_dir);
    auto stream = mx::default_stream(mx::default_device());
    const auto config = parse_mixed_qwen_config(snapshot_dir, options.layer_count);
    const auto weights = load_mixed_session_model_weights(snapshot_dir, config, stream);
    const auto plan = layer_plan(weights);
    const auto prefix = mixed_token_ids(options.seq_len, 1);
    const auto decode_tokens = mixed_token_ids(options.decode_len, 101);
    const auto shape_string =
        "seq=" + std::to_string(options.seq_len) +
        " decode=" + std::to_string(options.decode_len) +
        " max_seq=" + std::to_string(options.max_seq_len) +
        " layers=" + std::to_string(options.layer_count) +
        " plan=" + plan +
        " output=" + options.output_mode;
    const auto records = run_mixed_session_benchmarks(
        weights, config, options, shape_string, plan, prefix, decode_tokens, stream);
    for (const auto& record : records) {
      if (options.format == "json") {
        print_mixed_session_json(record);
      } else {
        print_mixed_session_line(record);
      }
    }
  } catch (const std::exception& error) {
    std::cerr << "mlxcpp_mixed_session_bench failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
