cmake_minimum_required(VERSION 3.25)
project(lestor_dpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(DOCA_ROOT "/opt/mellanox/doca" CACHE PATH "DOCA SDK installation")
find_package(Threads REQUIRED)
find_path(DOCA_INCLUDE_DIR doca_dev.h HINTS "${DOCA_ROOT}/include" REQUIRED)

add_executable(${PROJECT_NAME}
    src/common/common.cpp
    src/communication/dpu_communication.cpp
    src/compression/compress_common.cpp
    src/compression/dpu_compress.cpp
    src/dma/dma_common.cpp
    src/dma/dpu_dma.cpp
    src/dpu_main.cpp
    src/hashing/dpu_hashing.cpp
    src/init.cpp
    src/tools/tools.cpp
    src/utils/pack.cpp
    src/utils/utils.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE
    include
    include/common
    include/communication
    include/compression
    include/dma
    include/hashing
    include/tools
    include/utils
    ${DOCA_INCLUDE_DIR}
)
target_compile_definitions(${PROJECT_NAME} PRIVATE DOCA_ALLOW_EXPERIMENTAL_API)
# Keep protocol and buffer checks active in optimized builds.
target_compile_options(${PROJECT_NAME} PRIVATE -O3 -UNDEBUG)
target_link_libraries(${PROJECT_NAME} PRIVATE Threads::Threads)

foreach(component IN ITEMS argp cc comm_channel common dma sha compress)
    find_library(DOCA_${component}_LIBRARY NAMES doca_${component}
        HINTS "${DOCA_ROOT}/lib/aarch64-linux-gnu" "${DOCA_ROOT}/lib" REQUIRED)
    target_link_libraries(${PROJECT_NAME} PRIVATE "${DOCA_${component}_LIBRARY}")
endforeach()
