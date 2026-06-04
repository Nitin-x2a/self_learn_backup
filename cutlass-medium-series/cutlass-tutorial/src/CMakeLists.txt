cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(cuda_to_cutlass LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# CUTLASS include path — set CUTLASS_DIR to your CUTLASS root
# e.g.: cmake -DCUTLASS_DIR=/path/to/cutlass ..
set(CUTLASS_DIR "" CACHE PATH "Path to CUTLASS root directory")
if(NOT CUTLASS_DIR)
    message(FATAL_ERROR "Set -DCUTLASS_DIR=/path/to/cutlass")
endif()

# Article 5 kernel (TO BE COMPLETED)
# add_executable(gemm_f16_sm80 article5/gemm_f16_sm80.cu)
# target_include_directories(gemm_f16_sm80 PRIVATE ${CUTLASS_DIR}/include)
# set_target_properties(gemm_f16_sm80 PROPERTIES CUDA_ARCHITECTURES "80")
