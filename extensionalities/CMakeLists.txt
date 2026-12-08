# File: extensionalities/CMakeLists.txt
# Purpose: Standalone downstream CMake project for Alpaca.cpp extensions.
#          Consumes upstream ggml-org/llama.cpp via add_subdirectory(... EXCLUDE_FROM_ALL)
#          with zero edits to upstream root or source CMake files.

cmake_minimum_required(VERSION 3.18)
project(alpacacpp LANGUAGES C CXX)

set(ALPACA_FLAVOR "upstream" CACHE STRING "Backbone engine flavor to build: upstream (ggml-org/llama.cpp) or bonsai (PrismML-Eng/llama.cpp)")
set_property(CACHE ALPACA_FLAVOR PROPERTY STRINGS upstream bonsai)

if(ALPACA_FLAVOR STREQUAL "upstream")
    get_filename_component(ALPACA_UPSTREAM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
elseif(ALPACA_FLAVOR STREQUAL "bonsai")
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(ALPACA_BONSAI_SRC_DIR "${CMAKE_CURRENT_BINARY_DIR}/bonsai-upstream-src")
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/scripts/bonsai_sync.py"
                materialize --output "${ALPACA_BONSAI_SRC_DIR}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
        RESULT_VARIABLE _bonsai_rc
        OUTPUT_VARIABLE _bonsai_out
        ERROR_VARIABLE _bonsai_err
    )
    if(NOT _bonsai_rc EQUAL 0)
        message(FATAL_ERROR "Failed to materialize extensionalities/bonsai source tree:\n${_bonsai_err}")
    endif()
    message(STATUS "Alpaca Bonsai source materialized: ${_bonsai_out}")
    set(ALPACA_UPSTREAM_ROOT "${ALPACA_BONSAI_SRC_DIR}")
else()
    message(FATAL_ERROR "Unsupported ALPACA_FLAVOR='${ALPACA_FLAVOR}' (expected 'upstream' or 'bonsai')")
endif()

file(READ "${ALPACA_UPSTREAM_ROOT}/include/llama.h" _alpaca_llama_h_contents)
string(FIND "${_alpaca_llama_h_contents}" "llama_set_embeddings_nextn" _nextn_pos)
if(_nextn_pos GREATER -1)
    set(ALPACA_HAS_EMBEDDINGS_NEXTN 1)
else()
    set(ALPACA_HAS_EMBEDDINGS_NEXTN 0)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# Disable unneeded upstream extras by default unless explicitly overridden by the caller.
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "llama: build tests")
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "llama: build examples")
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "llama: build server example")
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "llama: build tools")
set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "llama: build common utils library")
set(LLAMA_BUILD_MTMD     ON  CACHE BOOL "llama: build tools/mtmd library standalone")
set(LLAMA_BUILD_APP      OFF CACHE BOOL "llama: build unified app")
set(LLAMA_CURL           OFF CACHE BOOL "llama: use libcurl")
set(LLAMA_OPENSSL        OFF CACHE BOOL "llama: use openssl")
set(LLAMA_TOOLS_INSTALL  OFF CACHE BOOL "llama: install tools")
set(LLAMA_TESTS_INSTALL  OFF CACHE BOOL "llama: install tests")

find_package(Threads REQUIRED)

add_subdirectory(
    "${ALPACA_UPSTREAM_ROOT}"
    "${CMAKE_CURRENT_BINARY_DIR}/upstream-llama.cpp"
    EXCLUDE_FROM_ALL
)

add_subdirectory(src/clairic-head)
add_subdirectory(src/clairvoyance-2b-decisions)

enable_testing()

add_executable(alpaca-smoke-test
    tests/alpaca_smoke_test.cpp
)
target_include_directories(alpaca-smoke-test
    PRIVATE
        "${ALPACA_UPSTREAM_ROOT}/src"
)
target_link_libraries(alpaca-smoke-test
    PRIVATE
        llama
        clairic-head
        alpaca-llama-bridge
        Threads::Threads
)
target_compile_definitions(alpaca-smoke-test
    PRIVATE
        ALPACA_HAS_EMBEDDINGS_NEXTN=${ALPACA_HAS_EMBEDDINGS_NEXTN}
        $<$<STREQUAL:${ALPACA_FLAVOR},bonsai>:ALPACA_FLAVOR_BONSAI=1>
)
target_compile_features(alpaca-smoke-test PRIVATE cxx_std_17)

add_test(NAME alpaca-smoke-test COMMAND alpaca-smoke-test)
add_test(NAME clairvoyance-2b-decisions-test COMMAND clairvoyance-2b-decisions-test)
