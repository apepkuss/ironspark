cmake_minimum_required(VERSION 3.20)

project(ironspark_mlxcpp_operator_bench LANGUAGES CXX)

add_executable(mlxcpp_operator_bench mlxcpp_operator_bench.cc)
target_compile_features(mlxcpp_operator_bench PRIVATE cxx_std_17)
target_compile_options(mlxcpp_operator_bench PRIVATE -Wall -Wextra -Wpedantic)
