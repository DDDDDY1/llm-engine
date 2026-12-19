cmake_minimum_required(VERSION 3.18)
project(llm_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Sources are UTF-8 (comments use em dashes). MSVC on a CJK code page misreads them otherwise.
add_compile_options($<$<CXX_COMPILER_ID:MSVC>:/utf-8>)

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

# ---- C++ control-plane tests (CPU-only, no CUDA needed) ---------------------
foreach(t test_tensor test_kv_cache test_scheduler test_serving_scheduler)
    add_executable(${t} csrc/tests/${t}.cpp)
    target_include_directories(${t} PRIVATE csrc/include)
endforeach()

# Per-exercise progress checkers (local learning aids; not shipped in the repo).
foreach(checker phase1_progress phase3_progress scheduler_progress)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/csrc/tests/${checker}.cpp)
        add_executable(${checker} csrc/tests/${checker}.cpp)
        target_include_directories(${checker} PRIVATE csrc/include)
    endif()
endforeach()

# ---- CPU reference GEMM as a small library ---------------------------------
add_library(gemm_cpu STATIC cuda/gemm_cpu.cpp)
target_include_directories(gemm_cpu PRIVATE cuda)

# ---- CUDA targets ----------------------------------------------------------
if(HAVE_CUDA)
    add_executable(bench_gemm benchmarks/bench_gemm.cu cuda/gemm.cu)
    target_include_directories(bench_gemm PRIVATE csrc/include cuda)
    target_compile_definitions(bench_gemm PRIVATE LT_WITH_CUDA)
    target_link_libraries(bench_gemm PRIVATE gemm_cpu)
    set_target_properties(bench_gemm PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    message(STATUS "CUDA enabled — bench_gemm will be built")

    # Optional local-only reference benchmark (reference/ is not shipped in the repo).
    option(BUILD_REFERENCE "Also build the reference-solution benchmark" OFF)
    if(BUILD_REFERENCE AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/reference/gemm.cu)
        add_executable(bench_gemm_ref benchmarks/bench_gemm.cu reference/gemm.cu reference/gemm_cpu.cpp)
        target_include_directories(bench_gemm_ref PRIVATE csrc/include cuda)
        target_compile_definitions(bench_gemm_ref PRIVATE LT_WITH_CUDA)
        set_target_properties(bench_gemm_ref PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
        message(STATUS "Reference benchmark (bench_gemm_ref) will be built")
    endif()
endif()

enable_testing()
add_test(NAME tensor COMMAND test_tensor)
add_test(NAME kv_cache COMMAND test_kv_cache)
add_test(NAME scheduler COMMAND test_scheduler)
add_test(NAME serving_scheduler COMMAND test_serving_scheduler)
