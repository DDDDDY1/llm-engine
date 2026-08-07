cmake_minimum_required(VERSION 3.18)
project(llm_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA is optional. Auto-detect unless the user forces it on/off.
include(CheckLanguage)
# Tri-state: AUTO (detect), ON (require), or OFF (disable).
# NOTE: must be a cached STRING, not option() — option() coerces "AUTO" to OFF.
set(USE_CUDA "AUTO" CACHE STRING "Build the CUDA GEMM kernels and benchmark: AUTO, ON, or OFF")

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89 90)
endif()

set(HAVE_CUDA OFF)
if(NOT USE_CUDA STREQUAL "OFF")
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(HAVE_CUDA ON)
    elseif(USE_CUDA STREQUAL "ON")
        message(FATAL_ERROR "USE_CUDA=ON but no CUDA compiler was found")
    else()
        message(STATUS "CUDA not found — building CPU-only targets")
    endif()
endif()

# ---- Tests (CPU-only, no CUDA needed) --------------------------------------
add_executable(test_tensor tests/test_tensor.cpp)
target_include_directories(test_tensor PRIVATE include)

add_executable(test_kv_cache tests/test_kv_cache.cpp)
target_include_directories(test_kv_cache PRIVATE include)

add_executable(test_scheduler tests/test_scheduler.cpp)
target_include_directories(test_scheduler PRIVATE include)

# Per-exercise progress checkers (local learning aids; not shipped in the repo).
foreach(checker phase1_progress phase3_progress scheduler_progress)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/${checker}.cpp)
        add_executable(${checker} tests/${checker}.cpp)
        target_include_directories(${checker} PRIVATE include)
    endif()
endforeach()

# ---- CPU reference GEMM as a small library ---------------------------------
add_library(gemm_cpu STATIC kernels/gemm_cpu.cpp)
target_include_directories(gemm_cpu PRIVATE kernels)

# ---- CUDA targets ----------------------------------------------------------
if(HAVE_CUDA)
    add_executable(bench_gemm bench/bench_gemm.cu kernels/gemm.cu)
    target_include_directories(bench_gemm PRIVATE include kernels)
    target_compile_definitions(bench_gemm PRIVATE LT_WITH_CUDA)
    target_link_libraries(bench_gemm PRIVATE gemm_cpu)
    set_target_properties(bench_gemm PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    message(STATUS "CUDA enabled — bench_gemm will be built")

    # Optional local-only reference benchmark (reference/ is not shipped in the repo).
    option(BUILD_REFERENCE "Also build the reference-solution benchmark" OFF)
    if(BUILD_REFERENCE AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/reference/gemm.cu)
        add_executable(bench_gemm_ref bench/bench_gemm.cu reference/gemm.cu reference/gemm_cpu.cpp)
        target_include_directories(bench_gemm_ref PRIVATE include kernels)
        target_compile_definitions(bench_gemm_ref PRIVATE LT_WITH_CUDA)
        set_target_properties(bench_gemm_ref PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
        message(STATUS "Reference benchmark (bench_gemm_ref) will be built")
    endif()
endif()

enable_testing()
add_test(NAME tensor COMMAND test_tensor)
add_test(NAME kv_cache COMMAND test_kv_cache)
add_test(NAME scheduler COMMAND test_scheduler)
