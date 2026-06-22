#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view kBackend = "mlxcpp-nax";
constexpr std::string_view kOp = "q4_linear";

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
    std::size_t batch = 1;
    std::size_t warmup = 10;
    std::size_t iters = 100;
    std::string format = "line";
};

void print_usage() {
    std::cout
        << "usage: mlxcpp_operator_bench [--op q4_linear] "
        << "[--shape qwen35_hidden|qwen35_mlp_up|qwen35_mlp_down] "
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

bool next_value(int argc, char** argv, int* index, const char* name, std::string* output) {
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
        } else {
            std::cerr << "unknown mlxcpp_operator_bench argument " << arg << "\n";
            return false;
        }
    }

    if (options->op != kOp) {
        std::cerr << "unsupported op " << options->op << "; only q4_linear is supported\n";
        return false;
    }
    return true;
}

void print_skeleton_context(const Options& options) {
    std::cerr << "mlxcpp_operator_bench is a native NAX-enabled MLX C++ bench skeleton.\n";
    std::cerr << "backend=" << kBackend << " op=" << options.op
              << " shape_name=" << options.shape.name << " batch=" << options.batch
              << " in_features=" << options.shape.in_features
              << " out_features=" << options.shape.out_features
              << " group_size=" << options.shape.group_size
              << " warmup=" << options.warmup << " iters=" << options.iters
              << " format=" << options.format << "\n";
    std::cerr << "Wire this binary to ironmlx's NAX-enabled MLX C++ build before collecting data.\n";
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parse_options(argc, argv, &options)) {
        print_usage();
        return 1;
    }

    print_skeleton_context(options);
    return 2;
}
