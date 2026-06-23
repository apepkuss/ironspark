#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace {

namespace mx = mlx::core;
namespace fs = std::filesystem;

constexpr std::string_view kBackend = "mlxcpp-nax";
constexpr std::string_view kLayerOp = "qwen_full_attention_layer";
constexpr std::string_view kBlockOp = "qwen_full_attention_block";

enum class BenchSuite {
  Layer,
  PrefillOps,
  All,
};

struct Options {
  std::string model_dir;
  BenchSuite suite = BenchSuite::Layer;
  std::size_t layer = 3;
  std::size_t seq_len = 2;
  std::size_t warmup = 10;
  std::size_t iters = 100;
  std::string format = "line";
};

struct QwenConfig {
  std::size_t hidden_size;
  std::size_t intermediate_size;
  std::size_t head_dim;
  std::size_t num_attention_heads;
  std::size_t num_key_value_heads;
  std::size_t rotary_dim;
  std::size_t group_size;
  std::size_t bits;
  float rms_norm_eps;
  float rope_theta;
};

struct Q4Weight {
  mx::array weight;
  mx::array scales;
  mx::array biases;
  std::size_t in_features;
  std::size_t out_features;
};

struct DenseWeight {
  mx::array values;
};

struct LayerWeights {
  Q4Weight q_proj;
  Q4Weight k_proj;
  Q4Weight v_proj;
  Q4Weight o_proj;
  Q4Weight mlp_gate_proj;
  Q4Weight mlp_up_proj;
  Q4Weight mlp_down_proj;
  DenseWeight input_layernorm_weight;
  DenseWeight post_attention_layernorm_weight;
  DenseWeight q_norm_weight;
  DenseWeight k_norm_weight;
};

struct FullPrefillState {
  mx::array input;
  mx::array attention_input;
  mx::array q_and_gate;
  mx::array q_raw;
  mx::array q_gate;
  mx::array q;
  mx::array k_raw;
  mx::array k;
  mx::array v;
  mx::array q_rope;
  mx::array k_rope;
  mx::array context;
  mx::array gated_context;
  mx::array attention;
  mx::array attention_residual;
  mx::array mlp_input;
  mx::array mlp_gate;
  mx::array mlp_up;
  mx::array mlp_activated;
};

struct LatencyStats {
  double mean_us;
  double min_us;
  double p50_us;
  double p95_us;
  double max_us;
};

struct BenchRecord {
  std::string op;
  std::string mode;
  std::string shape;
  std::size_t layer;
  std::size_t seq_len;
  std::size_t hidden_size;
  std::size_t warmup;
  std::size_t iters;
  LatencyStats latency;
  double output_checksum;
  double output_abs_checksum;
};

void print_usage() {
  std::cout
      << "usage: mlxcpp_full_attention_layer_bench --model-dir PATH "
      << "[--suite layer|prefill-ops|all] [--layer N] [--seq-len N] "
      << "[--warmup N] [--iters N] [--format line|json]\n";
}

std::optional<std::size_t> parse_usize(const std::string& value) {
  char* end = nullptr;
  const auto parsed = std::strtoull(value.c_str(), &end, 10);
  if (end == value.c_str() || *end != '\0') {
    return std::nullopt;
  }
  return static_cast<std::size_t>(parsed);
}

bool next_value(
    int argc,
    char** argv,
    int* index,
    const char* name,
    std::string* output) {
  if (*index + 1 >= argc) {
    std::cerr << name << " requires a value\n";
    return false;
  }
  *index += 1;
  *output = argv[*index];
  return true;
}

bool parse_options(int argc, char** argv, Options* options) {
  for (int index = 1; index < argc; ++index) {
    const std::string arg = argv[index];
    std::string value;
    if (arg == "--help" || arg == "-h") {
      print_usage();
      std::exit(0);
    } else if (arg == "--model-dir") {
      if (!next_value(argc, argv, &index, "--model-dir", &value)) {
        return false;
      }
      options->model_dir = value;
    } else if (arg == "--suite") {
      if (!next_value(argc, argv, &index, "--suite", &value)) {
        return false;
      }
      if (value == "layer") {
        options->suite = BenchSuite::Layer;
      } else if (value == "prefill-ops") {
        options->suite = BenchSuite::PrefillOps;
      } else if (value == "all") {
        options->suite = BenchSuite::All;
      } else {
        std::cerr << "suite must be layer, prefill-ops, or all\n";
        return false;
      }
    } else if (arg == "--layer") {
      if (!next_value(argc, argv, &index, "--layer", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value()) {
        std::cerr << "layer must be a non-negative integer\n";
        return false;
      }
      options->layer = *parsed;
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
      std::cerr << "unknown mlxcpp_full_attention_layer_bench argument " << arg
                << "\n";
      return false;
    }
  }
  if (options->model_dir.empty()) {
    std::cerr << "--model-dir is required\n";
    return false;
  }
  return true;
}

std::string read_text_file(const fs::path& path) {
  std::ifstream input(path);
  if (!input) {
    std::ostringstream msg;
    msg << "failed to open " << path;
    throw std::runtime_error(msg.str());
  }
  std::ostringstream out;
  out << input.rdbuf();
  return out.str();
}

fs::path resolve_model_snapshot_dir(const std::string& model_dir) {
  const fs::path root(model_dir);
  if (fs::exists(root / "config.json") &&
      fs::exists(root / "model.safetensors.index.json")) {
    return root;
  }

  const auto main_ref = root / "refs" / "main";
  if (fs::exists(main_ref)) {
    auto revision = read_text_file(main_ref);
    revision.erase(std::remove_if(revision.begin(), revision.end(), [](char ch) {
      return ch == '\n' || ch == '\r' || ch == ' ' || ch == '\t';
    }), revision.end());
    const auto snapshot = root / "snapshots" / revision;
    if (fs::exists(snapshot / "config.json") &&
        fs::exists(snapshot / "model.safetensors.index.json")) {
      return snapshot;
    }
  }

  std::ostringstream msg;
  msg << "model dir " << root
      << " must be a snapshot with config.json/model.safetensors.index.json "
      << "or a Hugging Face cache repo with refs/main";
  throw std::runtime_error(msg.str());
}

std::size_t parse_json_usize(const std::string& json, std::string_view key) {
  const auto needle = "\"" + std::string(key) + "\"";
  const auto key_pos = json.find(needle);
  if (key_pos == std::string::npos) {
    throw std::runtime_error("missing numeric config key " + std::string(key));
  }
  const auto colon_pos = json.find(':', key_pos + needle.size());
  const auto value_begin = json.find_first_of("0123456789", colon_pos + 1);
  if (colon_pos == std::string::npos || value_begin == std::string::npos) {
    throw std::runtime_error("malformed numeric config key " + std::string(key));
  }
  std::size_t value_end = value_begin;
  while (value_end < json.size() &&
         std::isdigit(static_cast<unsigned char>(json[value_end]))) {
    ++value_end;
  }
  return std::stoull(json.substr(value_begin, value_end - value_begin));
}

float parse_json_float(const std::string& json, std::string_view key) {
  const auto needle = "\"" + std::string(key) + "\"";
  const auto key_pos = json.find(needle);
  if (key_pos == std::string::npos) {
    throw std::runtime_error("missing float config key " + std::string(key));
  }
  const auto colon_pos = json.find(':', key_pos + needle.size());
  const auto value_begin = json.find_first_of("-0123456789", colon_pos + 1);
  if (colon_pos == std::string::npos || value_begin == std::string::npos) {
    throw std::runtime_error("malformed float config key " + std::string(key));
  }
  std::size_t value_end = value_begin;
  while (value_end < json.size()) {
    const auto ch = json[value_end];
    if (!(std::isdigit(static_cast<unsigned char>(ch)) || ch == '.' ||
          ch == '-' || ch == '+' || ch == 'e' || ch == 'E')) {
      break;
    }
    ++value_end;
  }
  return std::stof(json.substr(value_begin, value_end - value_begin));
}

std::string parse_layer_type(const std::string& json, std::size_t layer) {
  const auto key_pos = json.find("\"layer_types\"");
  if (key_pos == std::string::npos) {
    throw std::runtime_error("missing layer_types config key");
  }
  const auto array_begin = json.find('[', key_pos);
  const auto array_end = json.find(']', array_begin);
  if (array_begin == std::string::npos || array_end == std::string::npos) {
    throw std::runtime_error("malformed layer_types config array");
  }
  std::size_t current = 0;
  std::size_t cursor = array_begin + 1;
  while (cursor < array_end) {
    const auto quote_begin = json.find('"', cursor);
    if (quote_begin == std::string::npos || quote_begin >= array_end) {
      break;
    }
    const auto quote_end = json.find('"', quote_begin + 1);
    if (quote_end == std::string::npos || quote_end > array_end) {
      throw std::runtime_error("unterminated layer_types string");
    }
    if (current == layer) {
      return json.substr(quote_begin + 1, quote_end - quote_begin - 1);
    }
    ++current;
    cursor = quote_end + 1;
  }
  std::ostringstream msg;
  msg << "layer " << layer << " is outside layer_types length " << current;
  throw std::runtime_error(msg.str());
}

QwenConfig parse_qwen_config(const fs::path& snapshot_dir, std::size_t layer) {
  const auto json = read_text_file(snapshot_dir / "config.json");
  const auto layer_type = parse_layer_type(json, layer);
  if (layer_type != "full_attention") {
    std::ostringstream msg;
    msg << "layer " << layer << " has type " << layer_type
        << ", expected full_attention";
    throw std::runtime_error(msg.str());
  }

  const auto head_dim = parse_json_usize(json, "head_dim");
  const auto partial_rotary_factor = parse_json_float(json, "partial_rotary_factor");
  const auto rotary_dim_f = static_cast<float>(head_dim) * partial_rotary_factor;
  const auto rotary_dim = static_cast<std::size_t>(std::lround(rotary_dim_f));
  if (rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0) {
    throw std::runtime_error("invalid rotary_dim derived from config");
  }

  return {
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
  };
}

std::string find_weight_map_shard(
    const std::string& index_json,
    const std::string& tensor_name) {
  const auto key = "\"" + tensor_name + "\"";
  const auto key_pos = index_json.find(key);
  if (key_pos == std::string::npos) {
    throw std::runtime_error("missing safetensors index entry for tensor " + tensor_name);
  }
  const auto colon_pos = index_json.find(':', key_pos + key.size());
  const auto quote_pos = index_json.find('"', colon_pos + 1);
  if (colon_pos == std::string::npos || quote_pos == std::string::npos) {
    throw std::runtime_error("malformed safetensors index entry for tensor " + tensor_name);
  }
  std::string shard;
  for (std::size_t index = quote_pos + 1; index < index_json.size(); ++index) {
    const auto ch = index_json[index];
    if (ch == '\\') {
      if (index + 1 >= index_json.size()) {
        break;
      }
      shard.push_back(index_json[++index]);
    } else if (ch == '"') {
      return shard;
    } else {
      shard.push_back(ch);
    }
  }
  throw std::runtime_error("unterminated safetensors shard string for tensor " + tensor_name);
}

fs::path resolve_tensor_shard(
    const fs::path& snapshot_dir,
    const std::string& tensor_name) {
  const auto index_json = read_text_file(snapshot_dir / "model.safetensors.index.json");
  const auto shard = find_weight_map_shard(index_json, tensor_name);
  const fs::path shard_path(shard);
  if (shard_path.is_absolute()) {
    return shard_path;
  }
  return snapshot_dir / shard_path;
}

mx::array copy_tensor_from_checkpoint(
    const fs::path& snapshot_dir,
    const std::string& tensor_name,
    mx::Stream stream) {
  const auto shard_path = resolve_tensor_shard(snapshot_dir, tensor_name);
  auto loaded = mx::load_safetensors(shard_path.string(), mx::Device(mx::Device::cpu));
  return mx::copy(loaded.first.at(tensor_name), stream);
}

Q4Weight load_q4_weight(
    const fs::path& snapshot_dir,
    const std::string& base_name,
    const QwenConfig& config,
    mx::Stream stream) {
  auto weight = copy_tensor_from_checkpoint(snapshot_dir, base_name + ".weight", stream);
  auto scales = copy_tensor_from_checkpoint(snapshot_dir, base_name + ".scales", stream);
  auto biases = copy_tensor_from_checkpoint(snapshot_dir, base_name + ".biases", stream);
  const auto out_features = static_cast<std::size_t>(weight.shape(-2));
  const auto in_features =
      static_cast<std::size_t>(weight.shape(-1)) * 32 / config.bits;
  return {
      std::move(weight),
      std::move(scales),
      std::move(biases),
      in_features,
      out_features,
  };
}

DenseWeight load_dense_weight(
    const fs::path& snapshot_dir,
    const std::string& tensor_name,
    mx::Stream stream) {
  return {copy_tensor_from_checkpoint(snapshot_dir, tensor_name, stream)};
}

LayerWeights load_layer_weights(
    const fs::path& snapshot_dir,
    std::size_t layer,
    const QwenConfig& config,
    mx::Stream stream) {
  const auto prefix = "language_model.model.layers." + std::to_string(layer);
  return {
      load_q4_weight(snapshot_dir, prefix + ".self_attn.q_proj", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".self_attn.k_proj", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".self_attn.v_proj", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".self_attn.o_proj", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".mlp.gate_proj", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".mlp.up_proj", config, stream),
      load_q4_weight(snapshot_dir, prefix + ".mlp.down_proj", config, stream),
      load_dense_weight(snapshot_dir, prefix + ".input_layernorm.weight", stream),
      load_dense_weight(snapshot_dir, prefix + ".post_attention_layernorm.weight", stream),
      load_dense_weight(snapshot_dir, prefix + ".self_attn.q_norm.weight", stream),
      load_dense_weight(snapshot_dir, prefix + ".self_attn.k_norm.weight", stream),
  };
}

std::vector<float> deterministic_input(std::size_t seq_len, std::size_t hidden_size) {
  std::vector<float> values;
  values.reserve(seq_len * hidden_size);
  for (std::size_t index = 0; index < seq_len * hidden_size; ++index) {
    const auto centered = static_cast<float>(index % 97) - 48.0f;
    values.push_back(centered / 48.0f);
  }
  return values;
}

mx::Shape shape(std::initializer_list<std::size_t> dims) {
  mx::Shape output;
  output.reserve(dims.size());
  for (auto dim : dims) {
    output.push_back(static_cast<mx::ShapeElem>(dim));
  }
  return output;
}

mx::array q4_linear(
    const mx::array& input,
    const Q4Weight& weight,
    const QwenConfig& config,
    mx::Stream stream) {
  const std::optional<mx::array> biases{weight.biases};
  return mx::quantized_matmul(
      input,
      weight.weight,
      weight.scales,
      biases,
      true,
      static_cast<int>(config.group_size),
      static_cast<int>(config.bits),
      "affine",
      stream);
}

mx::array rms_norm(
    const mx::array& input,
    const DenseWeight& weight,
    float epsilon,
    mx::Stream stream) {
  const std::optional<mx::array> weight_array{weight.values};
  return mx::fast::rms_norm(input, weight_array, epsilon, stream);
}

mx::array to_attention_heads(
    const mx::array& input,
    std::size_t seq_len,
    std::size_t heads,
    std::size_t head_dim,
    mx::Stream stream) {
  auto by_token = mx::reshape(input, shape({seq_len, heads, head_dim}), stream);
  auto by_head = mx::transpose(by_token, {1, 0, 2}, stream);
  return mx::expand_dims(by_head, 0, stream);
}

mx::array from_attention_heads(
    const mx::array& input,
    std::size_t seq_len,
    std::size_t heads,
    std::size_t head_dim,
    mx::Stream stream) {
  auto by_head = mx::reshape(input, shape({heads, seq_len, head_dim}), stream);
  auto by_token = mx::transpose(by_head, {1, 0, 2}, stream);
  return mx::reshape(by_token, shape({seq_len * heads, head_dim}), stream);
}

mx::array apply_rope(
    const mx::array& input,
    std::size_t seq_len,
    std::size_t heads,
    const QwenConfig& config,
    mx::Stream stream) {
  auto heads_input = to_attention_heads(input, seq_len, heads, config.head_dim, stream);
  return mx::fast::rope(
      heads_input,
      static_cast<int>(config.rotary_dim),
      false,
      config.rope_theta,
      1.0f,
      0,
      std::nullopt,
      stream);
}

std::pair<mx::array, mx::array> split_q_gate(
    const mx::array& q_and_gate,
    const QwenConfig& config,
    std::size_t seq_len,
    mx::Stream stream) {
  auto head_blocks =
      mx::split(q_and_gate, static_cast<int>(config.num_attention_heads), 1, stream);
  std::vector<mx::array> q_blocks;
  std::vector<mx::array> gate_blocks;
  q_blocks.reserve(config.num_attention_heads);
  gate_blocks.reserve(config.num_attention_heads);
  for (const auto& head_block : head_blocks) {
    auto split_block = mx::split(head_block, 2, 1, stream);
    q_blocks.push_back(split_block[0]);
    gate_blocks.push_back(split_block[1]);
  }
  auto q_raw = mx::reshape(
      mx::concatenate(std::move(q_blocks), 1, stream),
      shape({seq_len * config.num_attention_heads, config.head_dim}),
      stream);
  auto q_gate = mx::reshape(
      mx::concatenate(std::move(gate_blocks), 1, stream),
      shape({seq_len * config.num_attention_heads, config.head_dim}),
      stream);
  return {q_raw, q_gate};
}

mx::array causal_attention_context(
    const mx::array& q_rope,
    const mx::array& k_rope,
    const mx::array& v,
    const QwenConfig& config,
    std::size_t seq_len,
    mx::Stream stream) {
  auto v_heads =
      to_attention_heads(v, seq_len, config.num_key_value_heads, config.head_dim, stream);
  auto context_heads = mx::fast::scaled_dot_product_attention(
      q_rope,
      k_rope,
      v_heads,
      1.0f / std::sqrt(static_cast<float>(config.head_dim)),
      "causal",
      std::nullopt,
      std::nullopt,
      stream);
  return from_attention_heads(
      context_heads, seq_len, config.num_attention_heads, config.head_dim, stream);
}

mx::array silu_mul(
    const mx::array& gate,
    const mx::array& up,
    mx::Stream stream) {
  return mx::multiply(
      mx::multiply(gate, mx::sigmoid(gate, stream), stream), up, stream);
}

mx::array gated_attention_context(
    const mx::array& q_gate,
    const mx::array& context,
    const QwenConfig& config,
    std::size_t seq_len,
    mx::Stream stream) {
  auto gated_context = mx::multiply(mx::sigmoid(q_gate, stream), context, stream);
  return mx::reshape(
      gated_context,
      shape({seq_len, config.num_attention_heads * config.head_dim}),
      stream);
}

mx::array full_attention_residual(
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

  auto q_rope = apply_rope(q, seq_len, config.num_attention_heads, config, stream);
  auto k_rope = apply_rope(k, seq_len, config.num_key_value_heads, config, stream);
  auto context =
      causal_attention_context(q_rope, k_rope, v, config, seq_len, stream);
  auto gated_context =
      gated_attention_context(q_gate, context, config, seq_len, stream);
  auto attention = q4_linear(gated_context, weights.o_proj, config, stream);
  return mx::add(input, attention, stream);
}

mx::array full_attention_block(
    const mx::array& input,
    const LayerWeights& weights,
    const QwenConfig& config,
    std::size_t seq_len,
    mx::Stream stream) {
  auto attention_residual =
      full_attention_residual(input, weights, config, seq_len, stream);
  auto mlp_input =
      rms_norm(attention_residual, weights.post_attention_layernorm_weight, config.rms_norm_eps, stream);
  auto gate = q4_linear(mlp_input, weights.mlp_gate_proj, config, stream);
  auto up = q4_linear(mlp_input, weights.mlp_up_proj, config, stream);
  auto activated = silu_mul(gate, up, stream);
  auto mlp = q4_linear(activated, weights.mlp_down_proj, config, stream);
  return mx::add(attention_residual, mlp, stream);
}

FullPrefillState prepare_full_prefill_state(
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
  auto k_raw = q4_linear(attention_input, weights.k_proj, config, stream);
  k_raw = mx::reshape(
      k_raw,
      shape({seq_len * config.num_key_value_heads, config.head_dim}),
      stream);
  auto k = rms_norm(k_raw, weights.k_norm_weight, config.rms_norm_eps, stream);
  auto v = q4_linear(attention_input, weights.v_proj, config, stream);
  v = mx::reshape(
      v,
      shape({seq_len * config.num_key_value_heads, config.head_dim}),
      stream);
  auto q_rope = apply_rope(q, seq_len, config.num_attention_heads, config, stream);
  auto k_rope = apply_rope(k, seq_len, config.num_key_value_heads, config, stream);
  auto context =
      causal_attention_context(q_rope, k_rope, v, config, seq_len, stream);
  auto gated_context =
      gated_attention_context(q_gate, context, config, seq_len, stream);
  auto attention = q4_linear(gated_context, weights.o_proj, config, stream);
  auto attention_residual = mx::add(input, attention, stream);
  auto mlp_input = rms_norm(
      attention_residual,
      weights.post_attention_layernorm_weight,
      config.rms_norm_eps,
      stream);
  auto mlp_gate = q4_linear(mlp_input, weights.mlp_gate_proj, config, stream);
  auto mlp_up = q4_linear(mlp_input, weights.mlp_up_proj, config, stream);
  auto mlp_activated = silu_mul(mlp_gate, mlp_up, stream);
  mx::eval(std::vector<mx::array>{
      attention_input,
      q_and_gate,
      q_raw,
      q_gate,
      q,
      k_raw,
      k,
      v,
      q_rope,
      k_rope,
      context,
      gated_context,
      attention,
      attention_residual,
      mlp_input,
      mlp_gate,
      mlp_up,
      mlp_activated});
  mx::synchronize(stream);

  return {
      input,
      std::move(attention_input),
      std::move(q_and_gate),
      std::move(q_raw),
      std::move(q_gate),
      std::move(q),
      std::move(k_raw),
      std::move(k),
      std::move(v),
      std::move(q_rope),
      std::move(k_rope),
      std::move(context),
      std::move(gated_context),
      std::move(attention),
      std::move(attention_residual),
      std::move(mlp_input),
      std::move(mlp_gate),
      std::move(mlp_up),
      std::move(mlp_activated),
  };
}

std::pair<double, double> checksum(std::vector<mx::array> outputs, mx::Stream stream);

std::pair<double, double> checksum(mx::array output, mx::Stream stream) {
  std::vector<mx::array> outputs{std::move(output)};
  const auto [sum, abs_sum] = checksum(outputs, stream);
  return {sum, abs_sum};
}

std::pair<double, double> checksum(std::vector<mx::array> outputs, mx::Stream stream) {
  double sum = 0.0;
  double abs_sum = 0.0;
  for (auto& output : outputs) {
    output = mx::astype(output, mx::float32, stream);
    auto host = mx::copy(output, mx::Device(mx::Device::cpu));
    mx::eval(host);
    mx::synchronize();
    const auto* data = host.data<float>();
    for (std::size_t index = 0; index < host.size(); ++index) {
      const auto value = static_cast<double>(data[index]);
      sum += value;
      abs_sum += std::abs(value);
    }
  }
  return {sum, abs_sum};
}

std::size_t total_size(const std::vector<mx::array>& outputs) {
  std::size_t size = 0;
  for (const auto& output : outputs) {
    size += output.size();
  }
  return size;
}

double percentile_nearest_rank(const std::vector<double>& sorted, double percentile) {
  const auto rank = static_cast<std::size_t>(
      std::ceil(percentile * static_cast<double>(sorted.size())));
  const auto index = std::min(rank == 0 ? 0 : rank - 1, sorted.size() - 1);
  return sorted[index];
}

LatencyStats calculate_stats(std::vector<double> samples_us) {
  if (samples_us.empty()) {
    throw std::runtime_error("benchmark needs at least one sample");
  }
  std::sort(samples_us.begin(), samples_us.end());
  const auto sum = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
  return {
      sum / static_cast<double>(samples_us.size()),
      samples_us.front(),
      percentile_nearest_rank(samples_us, 0.50),
      percentile_nearest_rank(samples_us, 0.95),
      samples_us.back(),
  };
}

BenchRecord run_bench(
    std::string op,
    std::string mode,
    const Options& options,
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
      std::move(op),
      std::move(mode),
      shape_string,
      options.layer,
      options.seq_len,
      config.hidden_size,
      options.warmup,
      options.iters,
      calculate_stats(std::move(samples_us)),
      output_checksum.first,
      output_checksum.second,
  };
}

std::string full_attention_op_name(std::string_view name) {
  return "qwen_full_attention_" + std::string(name);
}

BenchRecord run_prefill_op_bench(
    std::string_view name,
    const Options& options,
    const QwenConfig& config,
    const std::string& shape_string,
    mx::Stream stream,
    const std::function<std::vector<mx::array>()>& run_once) {
  const auto output_checksum = checksum(run_once(), stream);
  return run_bench(
      full_attention_op_name(name),
      "mlxcpp_nax_prefill_op",
      options,
      config,
      shape_string,
      output_checksum,
      run_once);
}

std::vector<BenchRecord> run_layer_benchmarks(
    const mx::array& input,
    const LayerWeights& weights,
    const QwenConfig& config,
    const Options& options,
    const std::string& shape_string,
    mx::Stream stream) {
  const auto residual_checksum = checksum(
      full_attention_residual(input, weights, config, options.seq_len, stream),
      stream);
  const auto block_checksum = checksum(
      full_attention_block(input, weights, config, options.seq_len, stream),
      stream);
  std::vector<BenchRecord> records;
  records.push_back(run_bench(
      std::string(kLayerOp),
      "mlxcpp_nax_residual",
      options,
      config,
      shape_string,
      residual_checksum,
      [&]() {
        return std::vector<mx::array>{
            full_attention_residual(input, weights, config, options.seq_len, stream)};
      }));
  records.push_back(run_bench(
      std::string(kBlockOp),
      "mlxcpp_nax_fused",
      options,
      config,
      shape_string,
      block_checksum,
      [&]() {
        return std::vector<mx::array>{
            full_attention_block(input, weights, config, options.seq_len, stream)};
      }));
  return records;
}

std::vector<BenchRecord> run_prefill_op_benchmarks(
    const FullPrefillState& state,
    const LayerWeights& weights,
    const QwenConfig& config,
    const Options& options,
    const std::string& shape_string,
    mx::Stream stream) {
  const auto seq_len = options.seq_len;
  std::vector<BenchRecord> records;
  records.push_back(run_prefill_op_bench(
      "input_norm",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{rms_norm(
            state.input,
            weights.input_layernorm_weight,
            config.rms_norm_eps,
            stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "q_proj",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            q4_linear(state.attention_input, weights.q_proj, config, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "k_proj",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            q4_linear(state.attention_input, weights.k_proj, config, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "v_proj",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            q4_linear(state.attention_input, weights.v_proj, config, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "qkv_batch",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            q4_linear(state.attention_input, weights.q_proj, config, stream),
            q4_linear(state.attention_input, weights.k_proj, config, stream),
            q4_linear(state.attention_input, weights.v_proj, config, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "split_q_gate",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        auto [q_raw, q_gate] =
            split_q_gate(state.q_and_gate, config, seq_len, stream);
        return std::vector<mx::array>{q_raw, q_gate};
      }));
  records.push_back(run_prefill_op_bench(
      "qk_norm",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            rms_norm(state.q_raw, weights.q_norm_weight, config.rms_norm_eps, stream),
            rms_norm(state.k_raw, weights.k_norm_weight, config.rms_norm_eps, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "qk_norm_batch",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            rms_norm(state.q_raw, weights.q_norm_weight, config.rms_norm_eps, stream),
            rms_norm(state.k_raw, weights.k_norm_weight, config.rms_norm_eps, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "q_rope",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            apply_rope(state.q, seq_len, config.num_attention_heads, config, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "k_rope",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            apply_rope(state.k, seq_len, config.num_key_value_heads, config, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "causal_attention",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{causal_attention_context(
            state.q_rope,
            state.k_rope,
            state.v,
            config,
            seq_len,
            stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "q_gate",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            mx::multiply(mx::sigmoid(state.q_gate, stream), state.context, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "o_proj",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            q4_linear(state.gated_context, weights.o_proj, config, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "attention_residual_add",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            mx::add(state.input, state.attention, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "post_attention_norm",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{rms_norm(
            state.attention_residual,
            weights.post_attention_layernorm_weight,
            config.rms_norm_eps,
            stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "mlp_gate_proj",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            q4_linear(state.mlp_input, weights.mlp_gate_proj, config, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "mlp_up_proj",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            q4_linear(state.mlp_input, weights.mlp_up_proj, config, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "mlp_silu_mul",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            silu_mul(state.mlp_gate, state.mlp_up, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "mlp_down_proj",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        return std::vector<mx::array>{
            q4_linear(state.mlp_activated, weights.mlp_down_proj, config, stream)};
      }));
  records.push_back(run_prefill_op_bench(
      "mlp_fused",
      options,
      config,
      shape_string,
      stream,
      [&]() {
        auto gate = q4_linear(state.mlp_input, weights.mlp_gate_proj, config, stream);
        auto up = q4_linear(state.mlp_input, weights.mlp_up_proj, config, stream);
        auto activated = silu_mul(gate, up, stream);
        return std::vector<mx::array>{
            q4_linear(activated, weights.mlp_down_proj, config, stream)};
      }));
  return records;
}

std::string json_number(double value) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(3) << value;
  return out.str();
}

void print_json(const BenchRecord& record) {
  std::cout << "{"
            << "\"backend\":\"" << kBackend << "\","
            << "\"op\":\"" << record.op << "\","
            << "\"mode\":\"" << record.mode << "\","
            << "\"shape\":\"" << record.shape << "\","
            << "\"layer\":" << record.layer << ","
            << "\"seq_len\":" << record.seq_len << ","
            << "\"hidden_size\":" << record.hidden_size << ","
            << "\"warmup\":" << record.warmup << ","
            << "\"iters\":" << record.iters << ","
            << "\"latency_us\":{"
            << "\"mean\":" << json_number(record.latency.mean_us) << ","
            << "\"min\":" << json_number(record.latency.min_us) << ","
            << "\"p50\":" << json_number(record.latency.p50_us) << ","
            << "\"p95\":" << json_number(record.latency.p95_us) << ","
            << "\"max\":" << json_number(record.latency.max_us) << "},"
            << "\"gbps\":null,"
            << "\"gflops\":null,"
            << "\"output_checksum\":" << json_number(record.output_checksum) << ","
            << "\"output_abs_checksum\":" << json_number(record.output_abs_checksum)
            << "}\n";
}

void print_line(const BenchRecord& record) {
  std::cout << std::fixed << std::setprecision(3)
            << "backend=" << kBackend
            << " op=" << record.op
            << " mode=" << record.mode
            << " shape=" << record.shape
            << " layer=" << record.layer
            << " seq_len=" << record.seq_len
            << " hidden_size=" << record.hidden_size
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

#ifndef IRONSPARK_MLXCPP_FULL_ATTENTION_NO_MAIN
int main(int argc, char** argv) {
  try {
    Options options;
    if (!parse_options(argc, argv, &options)) {
      print_usage();
      return 2;
    }

    const auto device = mx::Device(mx::Device::gpu);
    mx::set_default_device(device);
    const auto stream = mx::new_stream(device);
    mx::set_default_stream(stream);

    const auto snapshot_dir = resolve_model_snapshot_dir(options.model_dir);
    const auto config = parse_qwen_config(snapshot_dir, options.layer);
    const auto weights = load_layer_weights(snapshot_dir, options.layer, config, stream);
    const auto input_values = deterministic_input(options.seq_len, config.hidden_size);
    auto input = mx::array(
        input_values.begin(),
        shape({options.seq_len, config.hidden_size}),
        mx::float32);
    input = mx::copy(input, stream);
    mx::eval(input);
    mx::synchronize(stream);

    const auto shape_string = "layer=" + std::to_string(options.layer) +
        " seq_len=" + std::to_string(options.seq_len) +
        " hidden=" + std::to_string(config.hidden_size);

    std::vector<BenchRecord> records;
    if (options.suite == BenchSuite::Layer || options.suite == BenchSuite::All) {
      auto layer_records = run_layer_benchmarks(
          input, weights, config, options, shape_string, stream);
      records.insert(
          records.end(),
          std::make_move_iterator(layer_records.begin()),
          std::make_move_iterator(layer_records.end()));
    }
    if (options.suite == BenchSuite::PrefillOps || options.suite == BenchSuite::All) {
      const auto state =
          prepare_full_prefill_state(input, weights, config, options.seq_len, stream);
      auto op_records = run_prefill_op_benchmarks(
          state, weights, config, options, shape_string, stream);
      records.insert(
          records.end(),
          std::make_move_iterator(op_records.begin()),
          std::make_move_iterator(op_records.end()));
    }

    if (options.format == "json") {
      for (const auto& record : records) {
        print_json(record);
      }
    } else {
      for (const auto& record : records) {
        print_line(record);
      }
    }
  } catch (const std::exception& error) {
    std::cerr << "mlxcpp_full_attention_layer_bench failed: " << error.what()
              << "\n";
    return 1;
  }
  return 0;
}
#endif
