# File: extensionalities/src/clairvoyance-2b-decisions/CMakeLists.txt
# Purpose: Build downstream `clairvoyance-2b-decisions-core` static library,
#          CPU unit tests (`clairvoyance-2b-decisions-test`), and multimodal
#          CLI/HTTP runner (`clairvoyance-2b-decisions`) without editing upstream files.

add_library(clairvoyance-2b-decisions-core STATIC
    clairvoyance_decisions.h
    clairvoyance_decisions.cpp
)
target_include_directories(clairvoyance-2b-decisions-core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${ALPACA_UPSTREAM_ROOT}/vendor"
)
target_link_libraries(clairvoyance-2b-decisions-core
    PUBLIC
        Threads::Threads
)
target_compile_features(clairvoyance-2b-decisions-core PUBLIC cxx_std_17)

add_executable(clairvoyance-2b-decisions-test
    clairvoyance_decisions_test.cpp
)
target_link_libraries(clairvoyance-2b-decisions-test
    PRIVATE
        clairvoyance-2b-decisions-core
        Threads::Threads
)
target_compile_features(clairvoyance-2b-decisions-test PRIVATE cxx_std_17)

# Reuse upstream cpp-httplib when LLAMA_BUILD_COMMON=ON, else compile a local copy.
if(TARGET cpp-httplib)
    set(ALPACA_HTTPLIB_TARGET cpp-httplib)
else()
    add_library(alpaca-httplib STATIC
        "${ALPACA_UPSTREAM_ROOT}/vendor/cpp-httplib/httplib.cpp"
        "${ALPACA_UPSTREAM_ROOT}/vendor/cpp-httplib/httplib.h"
    )
    target_include_directories(alpaca-httplib
        PUBLIC
            "${ALPACA_UPSTREAM_ROOT}/vendor/cpp-httplib"
    )
    target_link_libraries(alpaca-httplib
        PRIVATE
            Threads::Threads
    )
    if(NOT MSVC)
        target_compile_options(alpaca-httplib PRIVATE -w)
    else()
        target_compile_options(alpaca-httplib PRIVATE /w)
    endif()
    target_compile_definitions(alpaca-httplib
        PRIVATE
            CPPHTTPLIB_LISTEN_BACKLOG=512
            CPPHTTPLIB_TCP_NODELAY=1
    )
    target_compile_features(alpaca-httplib PRIVATE cxx_std_17)
    set(ALPACA_HTTPLIB_TARGET alpaca-httplib)
endif()

file(READ "${ALPACA_UPSTREAM_ROOT}/tools/mtmd/mtmd-helper.h" _alpaca_mtmd_helper_h)
string(FIND "${_alpaca_mtmd_helper_h}" "mtmd_helper_get_capabilities" _mtmd_cap_pos)
if(_mtmd_cap_pos GREATER -1)
    set(ALPACA_HAS_MTMD_CAP 1)
else()
    set(ALPACA_HAS_MTMD_CAP 0)
endif()
string(FIND "${_alpaca_mtmd_helper_h}" "no_soundtrack" _mtmd_nosound_pos)
if(_mtmd_nosound_pos GREATER -1)
    set(ALPACA_HAS_MTMD_NO_SOUNDTRACK 1)
else()
    set(ALPACA_HAS_MTMD_NO_SOUNDTRACK 0)
endif()
string(FIND "${_alpaca_mtmd_helper_h}" "mtmd_helper_get_media_meta" _mtmd_meta_pos)
if(_mtmd_meta_pos GREATER -1)
    set(ALPACA_HAS_MTMD_MEDIA_META 1)
else()
    set(ALPACA_HAS_MTMD_MEDIA_META 0)
endif()

add_executable(clairvoyance-2b-decisions
    clairvoyance_decisions_live.cpp
)
target_include_directories(clairvoyance-2b-decisions
    PRIVATE
        "${ALPACA_UPSTREAM_ROOT}/vendor"
        "${ALPACA_UPSTREAM_ROOT}/vendor/cpp-httplib"
)
target_link_libraries(clairvoyance-2b-decisions
    PRIVATE
        clairvoyance-2b-decisions-core
        llama
        mtmd
        ${ALPACA_HTTPLIB_TARGET}
        Threads::Threads
)
target_compile_definitions(clairvoyance-2b-decisions
    PRIVATE
        ALPACA_HAS_MTMD_CAP=${ALPACA_HAS_MTMD_CAP}
        ALPACA_HAS_MTMD_NO_SOUNDTRACK=${ALPACA_HAS_MTMD_NO_SOUNDTRACK}
        ALPACA_HAS_MTMD_MEDIA_META=${ALPACA_HAS_MTMD_MEDIA_META}
)
target_compile_features(clairvoyance-2b-decisions PRIVATE cxx_std_17)
