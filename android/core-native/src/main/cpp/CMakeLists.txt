cmake_minimum_required(VERSION 3.22.1)
project(ldm_native_core LANGUAGES CXX)

option(LDM_ENABLE_OPENCV "Link the OpenCV processing adapter" OFF)
option(LDM_ENABLE_VIPS "Link the libvips processing adapter" OFF)
option(LDM_ENABLE_ONNXRUNTIME "Link the ONNX Runtime inference adapter" OFF)
option(LDM_ENABLE_LLAMA_CPP "Link the llama.cpp inference adapter" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(ldm_engine STATIC
    src/json_util.cpp
    src/core_engine.cpp
    src/dataset_manager.cpp
    src/processing_engine.cpp
    src/ai_engine.cpp
)

target_include_directories(ldm_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(ldm_engine PUBLIC
    LDM_ENABLE_OPENCV=$<BOOL:${LDM_ENABLE_OPENCV}>
    LDM_ENABLE_VIPS=$<BOOL:${LDM_ENABLE_VIPS}>
    LDM_ENABLE_ONNXRUNTIME=$<BOOL:${LDM_ENABLE_ONNXRUNTIME}>
    LDM_ENABLE_LLAMA_CPP=$<BOOL:${LDM_ENABLE_LLAMA_CPP}>
)

target_compile_options(ldm_engine PRIVATE
    -fexceptions -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
)

if(LDM_ENABLE_OPENCV)
    find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc imgcodecs)
    target_link_libraries(ldm_engine PUBLIC ${OpenCV_LIBS})
endif()

if(LDM_ENABLE_VIPS)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(VIPS REQUIRED IMPORTED_TARGET vips)
    target_link_libraries(ldm_engine PUBLIC PkgConfig::VIPS)
endif()

if(LDM_ENABLE_ONNXRUNTIME)
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h REQUIRED)
    find_library(ONNXRUNTIME_LIBRARY onnxruntime REQUIRED)
    target_include_directories(ldm_engine PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(ldm_engine PUBLIC ${ONNXRUNTIME_LIBRARY})
endif()

if(LDM_ENABLE_LLAMA_CPP)
    if(NOT DEFINED LDM_LLAMA_CPP_SOURCE_DIR OR
       NOT EXISTS "${LDM_LLAMA_CPP_SOURCE_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "Set LDM_LLAMA_CPP_SOURCE_DIR to a pinned llama.cpp checkout.")
    endif()
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    add_subdirectory("${LDM_LLAMA_CPP_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)
    target_link_libraries(ldm_engine PUBLIC llama)
endif()

add_library(ldm_core SHARED src/jni_bridge.cpp)
target_include_directories(ldm_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(ldm_core PRIVATE -fexceptions -Wall -Wextra -Wpedantic)

find_library(android-log log REQUIRED)
target_link_libraries(ldm_core PRIVATE ldm_engine ${android-log})
