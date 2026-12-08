# File: extensionalities/src/clairic-head/CMakeLists.txt
# Purpose: Build downstream `clairic-head` and `alpaca-llama-bridge` static libraries
#          plus `alpaca-clairic-head` and `alpaca-clairic-live` executables without
#          modifying any upstream llama.cpp CMakeLists.txt or source files.

add_library(clairic-head STATIC
    clairic_head.h
    clairic_head.cpp
)
target_include_directories(clairic-head
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE
        "${ALPACA_UPSTREAM_ROOT}/vendor"
)
target_link_libraries(clairic-head
    PUBLIC
        ggml
        Threads::Threads
)
target_compile_features(clairic-head PUBLIC cxx_std_17)

add_library(alpaca-llama-bridge STATIC
    alpaca_llama_bridge.h
    alpaca_llama_bridge.cpp
)
target_include_directories(alpaca-llama-bridge
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE
        "${ALPACA_UPSTREAM_ROOT}/src"
)
target_link_libraries(alpaca-llama-bridge
    PUBLIC
        llama
)
target_compile_features(alpaca-llama-bridge PUBLIC cxx_std_17)

add_executable(alpaca-clairic-head
    clairic_head_test.cpp
)
target_link_libraries(alpaca-clairic-head
    PRIVATE
        clairic-head
        Threads::Threads
)
target_compile_features(alpaca-clairic-head PRIVATE cxx_std_17)

add_executable(alpaca-clairic-live
    clairic_live.cpp
)
target_include_directories(alpaca-clairic-live
    PRIVATE
        "${ALPACA_UPSTREAM_ROOT}/vendor"
)
target_link_libraries(alpaca-clairic-live
    PRIVATE
        llama
        clairic-head
        alpaca-llama-bridge
        Threads::Threads
)
target_compile_definitions(alpaca-clairic-live
    PRIVATE
        ALPACA_HAS_EMBEDDINGS_NEXTN=${ALPACA_HAS_EMBEDDINGS_NEXTN}
)
target_compile_features(alpaca-clairic-live PRIVATE cxx_std_17)
