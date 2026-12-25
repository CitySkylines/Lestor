cmake_minimum_required(VERSION 3.25)
project(lestor_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(DOCA_ROOT "/opt/mellanox/doca" CACHE PATH "DOCA SDK installation")
find_package(Threads REQUIRED)
find_path(DOCA_INCLUDE_DIR doca_dev.h HINTS "${DOCA_ROOT}/include" REQUIRED)
find_package(ZLIB REQUIRED)
find_path(JSON_INCLUDE_DIR nlohmann/json.hpp REQUIRED)

add_executable(${PROJECT_NAME}
    src/benchmark.cpp
    src/chunking/avx_chunking_common.cpp
    src/chunking/chunking_common.cpp
    src/chunking/freeze_mask.cpp
    src/chunking/perm_layout.cpp
    src/chunking/tensorcdc_chunking.cpp
    src/common/common.cpp
    src/common/engine.cpp
    src/common/zlib_raw.cpp
    src/communication/host_communication.cpp
    src/config/config.cpp
    src/config/config_error.cpp
    src/config/parser.cpp
    src/dma/dma_common.cpp
    src/dma/host_dma.cpp
    src/index/index.cpp
    src/index/manifest.cpp
    src/index/packfile.cpp
    src/index/tensor_index.cpp
    src/init.cpp
    src/tools/tools.cpp
    src/utils/pack.cpp
    src/utils/utils.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE
    include
    include/chunking
    include/common
    include/communication
    include/config
    include/dma
    include/index
    include/tools
    include/utils
    ${DOCA_INCLUDE_DIR}
    ${JSON_INCLUDE_DIR}
)
target_compile_definitions(${PROJECT_NAME} PRIVATE DOCA_ALLOW_EXPERIMENTAL_API)
# Keep protocol and buffer checks active in optimized builds.
target_compile_options(${PROJECT_NAME} PRIVATE -O3 -UNDEBUG -mavx512f -mavx512vl -mavx512bw)
target_link_libraries(${PROJECT_NAME} PRIVATE Threads::Threads ZLIB::ZLIB)

foreach(component IN ITEMS argp cc comm_channel common dma)
    find_library(DOCA_${component}_LIBRARY NAMES doca_${component}
        HINTS "${DOCA_ROOT}/lib/x86_64-linux-gnu" "${DOCA_ROOT}/lib" REQUIRED)
    target_link_libraries(${PROJECT_NAME} PRIVATE "${DOCA_${component}_LIBRARY}")
endforeach()
