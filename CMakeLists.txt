cmake_minimum_required(VERSION 3.18)
project(ALNS_VRP_RPD LANGUAGES CXX CUDA)

# C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# CUDA architecture - optimize for A100/H100
set(CMAKE_CUDA_ARCHITECTURES 80 89 90)

# Compiler flags
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG --use_fast_math")
set(CMAKE_CUDA_FLAGS_DEBUG "-g -G -O0")

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/cuda
)

# Source files
set(CUDA_SOURCES
    src/cuda/evaluation_kernels.cu
    src/cuda/destroy_operators.cu
    src/cuda/repair_operators.cu
    src/cuda/alns_main.cu
)

set(HOST_SOURCES
    src/host/problem_loader.cpp
    src/host/initial_solution.cpp
    src/host/multi_gpu_controller.cpp
)

# Create CUDA library
add_library(alns_cuda STATIC ${CUDA_SOURCES})
target_include_directories(alns_cuda PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/cuda
)
set_target_properties(alns_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(alns_cuda CUDA::cudart)

# Create host library
add_library(alns_host STATIC ${HOST_SOURCES})
target_include_directories(alns_host PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/cuda
)
target_link_libraries(alns_host alns_cuda CUDA::cudart)

# Main executable
add_executable(alns_vrp_rpd src/main.cpp)
target_link_libraries(alns_vrp_rpd alns_host alns_cuda CUDA::cudart)

# Installation
install(TARGETS alns_vrp_rpd DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)

# Tests (optional)
option(BUILD_TESTS "Build tests" OFF)
if(BUILD_TESTS)
    enable_testing()

    add_executable(test_evaluation test/test_evaluation.cu)
    target_link_libraries(test_evaluation alns_cuda CUDA::cudart)
    add_test(NAME test_evaluation COMMAND test_evaluation)

    add_executable(test_operators test/test_operators.cu)
    target_link_libraries(test_operators alns_cuda CUDA::cudart)
    add_test(NAME test_operators COMMAND test_operators)
endif()

# Print configuration summary
message(STATUS "")
message(STATUS "ALNS VRP-RPD Configuration:")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  CXX compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "  CUDA compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "")
