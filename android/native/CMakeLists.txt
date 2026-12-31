cmake_minimum_required(VERSION 3.24)
project(volna_android LANGUAGES C CXX)
if(NOT ANDROID OR NOT ANDROID_ABI STREQUAL "arm64-v8a")
    message(FATAL_ERROR "Use the Android NDK arm64-v8a toolchain")
endif()
set(LLAMA "${VOLNA_TREE}/llama.cpp-b13368")
# GGML embeds __FILE__ in diagnostics even in stripped release binaries.
# Keep build-machine directory names out of APKs.
add_compile_options(
    "-ffile-prefix-map=${VOLNA_TREE}=core"
    "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=native"
    "-ffile-prefix-map=${VOLNA_SOURCE}/wide=wide"
    "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build"
    "-ffile-prefix-map=${CMAKE_ANDROID_NDK}=ndk")
add_subdirectory("${LLAMA}" upstream EXCLUDE_FROM_ALL)
add_library(volna SHARED Bridge.cpp)
target_include_directories(volna PRIVATE "${VOLNA_TREE}" "${VOLNA_SOURCE}/wide" "${LLAMA}/vendor")
target_compile_features(volna PRIVATE cxx_std_17)
target_compile_definitions(volna PRIVATE VOLNA_ANDROID_CPU VOLNA_STATIC VOLNA_TREE_BUILD)
if(GGML_CPU_REPACK)
    target_compile_definitions(volna PRIVATE VOLNA_ANDROID_REPACK=1)
endif()
target_compile_options(volna PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
target_link_options(volna PRIVATE -Wl,--no-undefined -Wl,--exclude-libs,ALL -Wl,-z,max-page-size=16384)
target_link_libraries(volna PRIVATE llama ggml log)
