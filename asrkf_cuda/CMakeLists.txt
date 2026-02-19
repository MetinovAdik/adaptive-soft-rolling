cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(asrkf_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)

find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    find_package(pybind11 CONFIG REQUIRED)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;86")
endif()

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr --expt-extended-lambda")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 --use_fast_math")
set(CMAKE_CUDA_FLAGS_DEBUG "-G -g -O0")

set(CUDA_SOURCES
    csrc/relevance_kernel.cu
    csrc/freeze_decision.cu
    csrc/state_manager.cu
    csrc/index_compaction.cu
    csrc/transfer_manager.cu
    csrc/entropy_monitor.cu
)

set(CPP_SOURCES
    csrc/bindings.cpp
)

pybind11_add_module(asrkf_cuda_ext ${CUDA_SOURCES} ${CPP_SOURCES})

target_include_directories(asrkf_cuda_ext PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(asrkf_cuda_ext PRIVATE
    CUDA::cudart
    CUDA::cuda_driver
)

set_target_properties(asrkf_cuda_ext PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

install(TARGETS asrkf_cuda_ext DESTINATION ${Python3_SITEARCH}/asrkf_cuda)
