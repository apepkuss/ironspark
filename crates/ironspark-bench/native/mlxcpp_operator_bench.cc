#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "mlx/mlx.h"

namespace {

namespace mx = mlx::core;
namespace fs = std::filesystem;

constexpr std::string_view kBackend = "mlxcpp-nax";
constexpr std::string_view kOp = "q4_linear";
constexpr std::string_view kMode = "mlxcpp_nax_micro";
constexpr int kQ4Bits = 4;

struct Q4LinearShape {
  std::string_view name;
  std::size_t in_features;
  std::size_t out_features;
  std::size_t group_size;
};

constexpr Q4LinearShape kShapes[] = {
    {"qwen35_hidden", 2560, 2560, 64},
    {"qwen35_mlp_up", 2560, 9216, 64},
    {"qwen35_mlp_down", 9216, 2560, 64},
};

struct Options {
  std::string op = std::string(kOp);
  Q4LinearShape shape = kShapes[0];
  std::optional<std::string> model_dir;
  std::optional<std::string> tensor_name;
  std::size_t batch = 1;
  std::size_t warmup = 10;
  std::size_t iters = 100;
  std::string format = "line";
  std::size_t group_size = 64;
  std::size_t bits = kQ4Bits;
};

struct Workload {
  std::uint64_t bytes_per_iter;
  std::uint64_t flops_per_iter;
};

struct LatencyStats {
  double mean_us;
  double min_us;
  double p50_us;
  double p95_us;
  double max_us;
};

struct BenchRecord {
  std::string mode;
  std::string shape_name;
  std::string shape;
  std::size_t batch;
  std::size_t in_features;
  std::size_t out_features;
  std::size_t group_size;
  std::size_t warmup;
  std::size_t iters;
  LatencyStats latency;
  double gbps;
  double gflops;
};

void print_usage() {
  std::cout
      << "usage: mlxcpp_operator_bench [--op q4_linear] "
      << "[--shape qwen35_hidden|qwen35_mlp_up|qwen35_mlp_down] "
      << "[--model-dir PATH --tensor TENSOR_BASE_NAME] "
      << "[--batch N] [--warmup N] [--iters N] [--format line|json]\n";
}

std::optional<Q4LinearShape> find_shape(std::string_view name) {
  for (const auto& shape : kShapes) {
    if (shape.name == name) {
      return shape;
    }
  }
  return std::nullopt;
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
    } else if (arg == "--op") {
      if (!next_value(argc, argv, &index, "--op", &value)) {
        return false;
      }
      options->op = value;
    } else if (arg == "--shape") {
      if (!next_value(argc, argv, &index, "--shape", &value)) {
        return false;
      }
      auto shape = find_shape(value);
      if (!shape.has_value()) {
        std::cerr << "unknown q4_linear shape " << value << "\n";
        return false;
      }
      options->shape = *shape;
    } else if (arg == "--model-dir") {
      if (!next_value(argc, argv, &index, "--model-dir", &value)) {
        return false;
      }
      options->model_dir = value;
    } else if (arg == "--tensor") {
      if (!next_value(argc, argv, &index, "--tensor", &value)) {
        return false;
      }
      options->tensor_name = value;
    } else if (arg == "--batch") {
      if (!next_value(argc, argv, &index, "--batch", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value() || *parsed == 0) {
        std::cerr << "batch must be a positive integer\n";
        return false;
      }
      options->batch = *parsed;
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
    } else if (arg == "--group-size") {
      if (!next_value(argc, argv, &index, "--group-size", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value() || *parsed == 0) {
        std::cerr << "group-size must be a positive integer\n";
        return false;
      }
      options->group_size = *parsed;
    } else if (arg == "--bits") {
      if (!next_value(argc, argv, &index, "--bits", &value)) {
        return false;
      }
      auto parsed = parse_usize(value);
      if (!parsed.has_value() || *parsed == 0) {
        std::cerr << "bits must be a positive integer\n";
        return false;
      }
      options->bits = *parsed;
    } else {
      std::cerr << "unknown mlxcpp_operator_bench argument " << arg << "\n";
      return false;
    }
  }

  if (options->op != kOp) {
    std::cerr << "unsupported op " << options->op
              << "; only q4_linear is supported\n";
    return false;
  }
  if (options->model_dir.has_value() != options->tensor_name.has_value()) {
    std::cerr << "--model-dir and --tensor must be provided together\n";
    return false;
  }
  if (options->bits != kQ4Bits) {
    std::cerr << "only q4 checkpoint tensors are supported\n";
    return false;
  }
  return true;
}

std::vector<float> patterned_values(std::size_t count, float scale) {
  std::vector<float> values;
  values.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    values.push_back((static_cast<float>(index % 23) - 11.0f) * scale);
  }
  return values;
}

mx::Shape mlx_shape(std::size_t rows, std::size_t cols) {
  return {
      static_cast<mx::ShapeElem>(rows),
      static_cast<mx::ShapeElem>(cols),
  };
}

std::string shape_string(const Options& options) {
  std::ostringstream out;
  out << "[" << options.batch << "," << options.shape.in_features << "]xq4["
      << options.shape.out_features << "," << options.shape.in_features
      << "],g=" << options.shape.group_size;
  return out.str();
}

std::string checkpoint_shape_string(
    std::string_view tensor_name,
    std::size_t batch,
    std::size_t in_features,
    std::size_t out_features,
    std::size_t group_size) {
  std::ostringstream out;
  out << tensor_name << ":[" << batch << "," << in_features << "]xq4["
      << out_features << "," << in_features << "],g=" << group_size;
  return out.str();
}

Workload q4_linear_workload(
    std::size_t batch,
    std::size_t in_features,
    std::size_t out_features,
    std::size_t group_size) {
  const auto groups_per_row = in_features / group_size;
  const auto input_bytes = batch * in_features * sizeof(float);
  const auto q4_weight_bytes = out_features * in_features / 2;
  const auto q4_metadata_bytes =
      2 * out_features * groups_per_row * sizeof(float);
  const auto output_bytes = batch * out_features * sizeof(float);
  const auto flops = 2 * batch * in_features * out_features;

  return {
      static_cast<std::uint64_t>(
          input_bytes + q4_weight_bytes + q4_metadata_bytes + output_bytes),
      static_cast<std::uint64_t>(flops),
  };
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

std::string json_number(double value) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(3) << value;
  return out.str();
}

void print_json(const BenchRecord& record) {
  std::cout << "{"
            << "\"backend\":\"" << kBackend << "\","
            << "\"op\":\"" << kOp << "\","
            << "\"mode\":\"" << record.mode << "\","
            << "\"shape\":\"" << record.shape << "\","
            << "\"shape_name\":\"" << record.shape_name << "\","
            << "\"batch\":" << record.batch << ","
            << "\"in_features\":" << record.in_features << ","
            << "\"out_features\":" << record.out_features << ","
            << "\"group_size\":" << record.group_size << ","
            << "\"warmup\":" << record.warmup << ","
            << "\"iters\":" << record.iters << ","
            << "\"latency_us\":{"
            << "\"mean\":" << json_number(record.latency.mean_us) << ","
            << "\"min\":" << json_number(record.latency.min_us) << ","
            << "\"p50\":" << json_number(record.latency.p50_us) << ","
            << "\"p95\":" << json_number(record.latency.p95_us) << ","
            << "\"max\":" << json_number(record.latency.max_us) << "},"
            << "\"gbps\":" << json_number(record.gbps) << ","
            << "\"gflops\":" << json_number(record.gflops) << "}\n";
}

void print_line(const BenchRecord& record) {
  std::cout << std::fixed << std::setprecision(3)
            << "backend=" << kBackend << " shape_name=" << record.shape_name
            << " batch=" << record.batch
            << " in_features=" << record.in_features
            << " out_features=" << record.out_features
            << " group_size=" << record.group_size
            << " mean_us=" << record.latency.mean_us
            << " min_us=" << record.latency.min_us
            << " p50_us=" << record.latency.p50_us
            << " p95_us=" << record.latency.p95_us
            << " max_us=" << record.latency.max_us
            << " gbps=" << record.gbps
            << " gflops=" << record.gflops << "\n";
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

std::string find_weight_map_shard(
    const std::string& index_json,
    const std::string& tensor_name) {
  const auto key = "\"" + tensor_name + "\"";
  const auto key_pos = index_json.find(key);
  if (key_pos == std::string::npos) {
    std::ostringstream msg;
    msg << "missing safetensors index entry for tensor " << tensor_name;
    throw std::runtime_error(msg.str());
  }
  const auto colon_pos = index_json.find(':', key_pos + key.size());
  if (colon_pos == std::string::npos) {
    std::ostringstream msg;
    msg << "malformed safetensors index entry for tensor " << tensor_name;
    throw std::runtime_error(msg.str());
  }
  const auto quote_pos = index_json.find('"', colon_pos + 1);
  if (quote_pos == std::string::npos) {
    std::ostringstream msg;
    msg << "missing safetensors shard string for tensor " << tensor_name;
    throw std::runtime_error(msg.str());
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

  std::ostringstream msg;
  msg << "unterminated safetensors shard string for tensor " << tensor_name;
  throw std::runtime_error(msg.str());
}

fs::path resolve_checkpoint_shard(
    const fs::path& snapshot_dir,
    const std::string& tensor_name) {
  const auto index_path = snapshot_dir / "model.safetensors.index.json";
  const auto weight_name = tensor_name + ".weight";
  const auto index_json = read_text_file(index_path);
  const auto shard = find_weight_map_shard(index_json, weight_name);
  const fs::path shard_path(shard);
  if (shard_path.is_absolute()) {
    return shard_path;
  }
  return snapshot_dir / shard_path;
}

BenchRecord run_checkpoint_q4_linear_bench(const Options& options) {
  const auto device = mx::Device(mx::Device::gpu);
  mx::set_default_device(device);
  const auto stream = mx::new_stream(device);
  mx::set_default_stream(stream);

  const auto snapshot_dir = resolve_model_snapshot_dir(*options.model_dir);
  const auto shard_path = resolve_checkpoint_shard(snapshot_dir, *options.tensor_name);
  auto loaded = mx::load_safetensors(shard_path.string(), mx::Device(mx::Device::cpu));
  auto& tensors = loaded.first;
  const auto weight_name = *options.tensor_name + ".weight";
  const auto scales_name = *options.tensor_name + ".scales";
  const auto biases_name = *options.tensor_name + ".biases";
  auto weight = mx::copy(tensors.at(weight_name), stream);
  auto scales = mx::copy(tensors.at(scales_name), stream);
  auto biases = mx::copy(tensors.at(biases_name), stream);

  const auto out_features = static_cast<std::size_t>(weight.shape(-2));
  const auto in_features =
      static_cast<std::size_t>(weight.shape(-1)) * 32 / options.bits;
  const auto input_values =
      patterned_values(options.batch * in_features, 0.00390625f);
  auto input = mx::array(
      input_values.begin(),
      mlx_shape(options.batch, in_features),
      mx::float32);
  input = mx::copy(input, stream);
  mx::eval(input, weight, scales, biases);
  mx::synchronize(stream);

  const std::optional<mx::array> affine_biases{biases};
  auto run_once = [&]() {
    auto output = mx::quantized_matmul(
        input,
        weight,
        scales,
        affine_biases,
        true,
        static_cast<int>(options.group_size),
        static_cast<int>(options.bits),
        "affine",
        stream);
    mx::eval(output);
    mx::synchronize(stream);
    volatile auto output_size = output.size();
    (void)output_size;
  };

  for (std::size_t index = 0; index < options.warmup; ++index) {
    run_once();
  }

  std::vector<double> samples_us;
  samples_us.reserve(options.iters);
  for (std::size_t index = 0; index < options.iters; ++index) {
    const auto started = std::chrono::steady_clock::now();
    run_once();
    const auto elapsed = std::chrono::steady_clock::now() - started;
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(elapsed).count());
  }

  const auto latency = calculate_stats(std::move(samples_us));
  const auto workload = q4_linear_workload(
      options.batch, in_features, out_features, options.group_size);
  const auto mean_seconds = latency.mean_us / 1'000'000.0;
  return {
      "mlxcpp_nax_checkpoint",
      *options.tensor_name,
      checkpoint_shape_string(
          *options.tensor_name,
          options.batch,
          in_features,
          out_features,
          options.group_size),
      options.batch,
      in_features,
      out_features,
      options.group_size,
      options.warmup,
      options.iters,
      latency,
      static_cast<double>(workload.bytes_per_iter) / mean_seconds / 1.0e9,
      static_cast<double>(workload.flops_per_iter) / mean_seconds / 1.0e9,
  };
}

BenchRecord run_q4_linear_bench(const Options& options) {
  const auto device = mx::Device(mx::Device::gpu);
  mx::set_default_device(device);
  const auto stream = mx::new_stream(device);
  mx::set_default_stream(stream);

  const auto input_values =
      patterned_values(options.batch * options.shape.in_features, 0.00390625f);
  const auto weight_values =
      patterned_values(options.shape.out_features * options.shape.in_features, 0.0005f);

  auto input = mx::array(
      input_values.begin(),
      mlx_shape(options.batch, options.shape.in_features),
      mx::float32);
  const auto raw_weight = mx::array(
      weight_values.begin(),
      mlx_shape(options.shape.out_features, options.shape.in_features),
      mx::float32);

  input = mx::copy(input, stream);
  auto quantized = mx::quantize(
      raw_weight,
      static_cast<int>(options.shape.group_size),
      kQ4Bits,
      "affine",
      std::nullopt,
      stream);
  if (quantized.size() != 3) {
    throw std::runtime_error("expected affine quantize to return packed, scales, biases");
  }
  mx::eval(input, quantized[0], quantized[1], quantized[2]);
  mx::synchronize(stream);

  const std::optional<mx::array> biases{quantized[2]};
  auto run_once = [&]() {
    auto output = mx::quantized_matmul(
        input,
        quantized[0],
        quantized[1],
        biases,
        true,
        static_cast<int>(options.shape.group_size),
        kQ4Bits,
        "affine",
        stream);
    mx::eval(output);
    mx::synchronize(stream);
    volatile auto output_size = output.size();
    (void)output_size;
  };

  for (std::size_t index = 0; index < options.warmup; ++index) {
    run_once();
  }

  std::vector<double> samples_us;
  samples_us.reserve(options.iters);
  for (std::size_t index = 0; index < options.iters; ++index) {
    const auto started = std::chrono::steady_clock::now();
    run_once();
    const auto elapsed = std::chrono::steady_clock::now() - started;
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(elapsed).count());
  }

  const auto latency = calculate_stats(std::move(samples_us));
  const auto workload = q4_linear_workload(
      options.batch,
      options.shape.in_features,
      options.shape.out_features,
      options.shape.group_size);
  const auto mean_seconds = latency.mean_us / 1'000'000.0;
  return {
      std::string(kMode),
      std::string(options.shape.name),
      shape_string(options),
      options.batch,
      options.shape.in_features,
      options.shape.out_features,
      options.shape.group_size,
      options.warmup,
      options.iters,
      latency,
      static_cast<double>(workload.bytes_per_iter) / mean_seconds / 1.0e9,
      static_cast<double>(workload.flops_per_iter) / mean_seconds / 1.0e9,
  };
}

} // namespace

int main(int argc, char** argv) {
  try {
    Options options;
    if (!parse_options(argc, argv, &options)) {
      print_usage();
      return 1;
    }

    const auto record = options.model_dir.has_value()
        ? run_checkpoint_q4_linear_bench(options)
        : run_q4_linear_bench(options);
    if (options.format == "json") {
      print_json(record);
    } else {
      print_line(record);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "mlxcpp_operator_bench failed: " << error.what() << "\n";
    return 1;
  }
}
