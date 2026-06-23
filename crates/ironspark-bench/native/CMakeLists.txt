cmake_minimum_required(VERSION 3.25)

project(ironspark_mlxcpp_operator_bench LANGUAGES CXX)

include(CTest)

set(IRONSPARK_MLX_SOURCE_DIR
    "/Users/xin/workspace/iron-rivals/mlx"
    CACHE PATH "Path to the MLX C++ source checkout used for this benchmark")
set(IRONSPARK_MLX_METAL_PATH
    "${CMAKE_CURRENT_BINARY_DIR}/mlx-metal"
    CACHE PATH "Isolated MLX metallib output directory for this benchmark")

if(NOT EXISTS "${IRONSPARK_MLX_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "IRONSPARK_MLX_SOURCE_DIR is not an MLX source checkout: ${IRONSPARK_MLX_SOURCE_DIR}")
endif()

file(MAKE_DIRECTORY "${IRONSPARK_MLX_METAL_PATH}")

set(MLX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_METAL ON CACHE BOOL "" FORCE)
set(MLX_BUILD_CPU ON CACHE BOOL "" FORCE)
set(MLX_BUILD_CUDA OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_GGUF ON CACHE BOOL "" FORCE)
set(MLX_BUILD_SAFETENSORS ON CACHE BOOL "" FORCE)
set(MLX_BUILD_PYTHON_STUBS ON CACHE BOOL "" FORCE)
set(MLX_METAL_DEBUG OFF CACHE BOOL "" FORCE)
set(MLX_METAL_JIT OFF CACHE BOOL "" FORCE)
set(MLX_USE_CCACHE ON CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(MLX_METAL_PATH "${IRONSPARK_MLX_METAL_PATH}" CACHE PATH "" FORCE)

add_subdirectory("${IRONSPARK_MLX_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/mlx-build" EXCLUDE_FROM_ALL)

get_target_property(_mlx_compile_definitions mlx COMPILE_DEFINITIONS)
if(_mlx_compile_definitions MATCHES "MLX_METAL_NO_NAX")
  message(FATAL_ERROR "MLX configured without NAX kernels; use full Xcode with macOS SDK 26.2+ / Metal 400+")
endif()

add_executable(mlxcpp_operator_bench mlxcpp_operator_bench.cc)
target_compile_features(mlxcpp_operator_bench PRIVATE cxx_std_20)
target_compile_options(
  mlxcpp_operator_bench
  PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-parameter -Wno-deprecated-copy)
target_link_libraries(mlxcpp_operator_bench PRIVATE mlx)

add_executable(mlxcpp_full_attention_layer_bench mlxcpp_full_attention_layer_bench.cc)
target_compile_features(mlxcpp_full_attention_layer_bench PRIVATE cxx_std_20)
target_compile_options(
  mlxcpp_full_attention_layer_bench
  PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-parameter -Wno-deprecated-copy)
target_link_libraries(mlxcpp_full_attention_layer_bench PRIVATE mlx)

add_executable(mlxcpp_full_session_bench mlxcpp_full_session_bench.cc)
target_compile_features(mlxcpp_full_session_bench PRIVATE cxx_std_20)
target_compile_options(
  mlxcpp_full_session_bench
  PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-parameter -Wno-deprecated-copy)
target_link_libraries(mlxcpp_full_session_bench PRIVATE mlx)

add_executable(mlxcpp_mixed_session_bench mlxcpp_mixed_session_bench.cc)
target_compile_features(mlxcpp_mixed_session_bench PRIVATE cxx_std_20)
target_compile_options(
  mlxcpp_mixed_session_bench
  PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-parameter -Wno-deprecated-copy)
target_link_libraries(mlxcpp_mixed_session_bench PRIVATE mlx)

if(BUILD_TESTING)
  add_test(
    NAME mlxcpp_operator_bench_json_smoke
    COMMAND
      mlxcpp_operator_bench --shape qwen35_hidden --batch 1 --warmup 0
      --iters 1 --format json)
  set_tests_properties(
    mlxcpp_operator_bench_json_smoke
    PROPERTIES PASS_REGULAR_EXPRESSION "\"backend\":\"mlxcpp-nax\"")

  add_test(
    NAME mlxcpp_full_attention_layer_bench_help_smoke
    COMMAND mlxcpp_full_attention_layer_bench --help)
  set_tests_properties(
    mlxcpp_full_attention_layer_bench_help_smoke
    PROPERTIES PASS_REGULAR_EXPRESSION "mlxcpp_full_attention_layer_bench")

  add_test(
    NAME mlxcpp_full_session_bench_help_smoke
    COMMAND mlxcpp_full_session_bench --help)
  set_tests_properties(
    mlxcpp_full_session_bench_help_smoke
    PROPERTIES PASS_REGULAR_EXPRESSION "mlxcpp_full_session_bench")

  add_test(
    NAME mlxcpp_mixed_session_bench_help_smoke
    COMMAND mlxcpp_mixed_session_bench --help)
  set_tests_properties(
    mlxcpp_mixed_session_bench_help_smoke
    PROPERTIES PASS_REGULAR_EXPRESSION "mlxcpp_mixed_session_bench")
endif()
