cmake_minimum_required(VERSION 3.22)
project(standalone)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_COMPILER_LAUNCHER ccache)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native")

# --- profiling support -------------------------------------------------
# Enable with: cmake -B build-profile -DPROFILE_BUILD=ON ...
# Keeps frame pointers + debug symbols so `perf record --call-graph` and
# `perf annotate` produce usable output, without affecting normal
# Release builds (this option defaults OFF).
option(PROFILE_BUILD "Build with -fno-omit-frame-pointer -g for perf profiling" OFF)
if(PROFILE_BUILD)
    message(STATUS "PROFILE_BUILD enabled: adding -fno-omit-frame-pointer -g")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-omit-frame-pointer -g")
    # Force debug info even under Release-style optimization levels.
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(CMAKE_BUILD_TYPE RelWithDebInfo)
    endif()
endif()
# -------------------------------------------------------------------------

execute_process(
COMMAND ${PYTHON_EXECUTABLE} -c "import pyarrow as pa; print(pa.get_include())"
OUTPUT_VARIABLE PATH_OUTPUT
ERROR_VARIABLE PATH_ERROR
OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
COMMAND ${PYTHON_EXECUTABLE} -c "import pyarrow as pa; print(pa.get_library_dirs()[0])"
OUTPUT_VARIABLE LIB_PATH_OUTPUT
OUTPUT_STRIP_TRAILING_WHITESPACE
)
# Store the path in a CMake variable
set(PYARROW_LIB_PATH "${LIB_PATH_OUTPUT}" CACHE INTERNAL "Path to pyarrow library directory")

# Store the path in a CMake variable
set(PYARROW_INCLUDE_PATH "${PATH_OUTPUT}" CACHE INTERNAL "Path to pyarrow include directory")

execute_process(
COMMAND ${PYTHON_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
OUTPUT_VARIABLE Pybind11_DIR
OUTPUT_STRIP_TRAILING_WHITESPACE
)
message(STATUS "Pybind11_DIR: ${Pybind11_DIR}")
message(STATUS "PYARROW_LIB_PATH: ${PYARROW_LIB_PATH}")

find_package(pybind11 REQUIRED PATHS ${Pybind11_DIR})

find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)

# simdjson (vendored amalgamation: simdjson.h + simdjson.cpp, checked
# directly into cppbackend/, same "no separate install" rationale as the
# vendored DuckDB below). Unlike the nlohmann::json single header it
# replaces, simdjson's runtime-CPU-dispatch machinery isn't fully
# header-only -- its out-of-line implementation must be compiled exactly
# once and linked in, so simdjson.cpp is added as a second source file to
# every executable that (transitively, via builtin.h) references it.
add_executable(standalone standalone.cpp simdjson.cpp)
target_include_directories(standalone PRIVATE ${PYARROW_INCLUDE_PATH})
if(APPLE)
# Apple's ld has no --no-as-needed; it does not drop unreferenced libs anyway.
target_link_libraries(standalone PRIVATE pybind11::embed arrow_python arrow arrow_compute PkgConfig::PCRE2)
else()
target_link_libraries(standalone PRIVATE pybind11::embed arrow_python arrow -Wl,--no-as-needed arrow_compute -Wl,--as-needed PkgConfig::PCRE2)
endif()
target_link_directories(standalone PRIVATE ${PYARROW_LIB_PATH})

# Vendored DuckDB (v1.5.5): the amalgamated duckdb.hpp -- byte-identical across
# platforms -- plus a prebuilt library per platform, checked directly into
# cppbackend/ so building UDFBench benchmarks needs no separate DuckDB install.
# macOS: universal (arm64+x86_64). Linux: x86_64.
if(APPLE)
set(DUCKDB_LIB "${CMAKE_CURRENT_SOURCE_DIR}/libduckdb.dylib")
else()
set(DUCKDB_LIB "${CMAKE_CURRENT_SOURCE_DIR}/libduckdb.so")
endif()

add_executable(clean_bench ${CMAKE_CURRENT_SOURCE_DIR}/../benchmarking/UDFBench/clean_bench.cpp ${CMAKE_CURRENT_SOURCE_DIR}/simdjson.cpp)
target_include_directories(clean_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PYARROW_INCLUDE_PATH})
target_link_libraries(clean_bench PRIVATE ${DUCKDB_LIB})
set_target_properties(clean_bench PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}")
# Generated per-UDF DuckDB benches (see benchmarking/UDFBench/dump_duckdb_benches.py):
# every *_bench.cpp next to clean_bench.cpp becomes an opt-in target (EXCLUDE_FROM_ALL).
file(GLOB HIPY_GENERATED_BENCHES ${CMAKE_CURRENT_SOURCE_DIR}/../benchmarking/UDFBench/*_bench.cpp)
foreach(bench_src ${HIPY_GENERATED_BENCHES})
  get_filename_component(bench_name ${bench_src} NAME_WE)
  if(NOT bench_name STREQUAL "clean_bench")
    add_executable(${bench_name} EXCLUDE_FROM_ALL ${bench_src} ${CMAKE_CURRENT_SOURCE_DIR}/simdjson.cpp)
    target_include_directories(${bench_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PYARROW_INCLUDE_PATH})
    target_link_libraries(${bench_name} PRIVATE pybind11::embed ${DUCKDB_LIB})
    set_target_properties(${bench_name} PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
endforeach()
