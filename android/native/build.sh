#!/bin/bash
# Android NDK cross-build, static C++ runtime, no network or connected device.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
if [[ -f "$root/metal/integrate.py" && ! -d "$root/dist/Volna-AI" ]]; then
    src=${VOLNA_SOURCE:-"$root"}
else
    src=${VOLNA_SOURCE:-"$root/dist/Volna-AI"}
fi
out=${VOLNA_ANDROID_NATIVE:-"$root/dist/Volna-Android/native"}
archive=${VOLNA_LLAMA_ARCHIVE:-"$HOME/Library/Application Support/Volna/llama.cpp-b13368.tar.gz"}
sdk=${ANDROID_SDK_ROOT:-${ANDROID_HOME:-"$HOME/Library/Android/sdk"}}
ndk=${ANDROID_NDK_HOME:-"$sdk/ndk/29.0.14206865"}
arch=${VOLNA_ARM_ARCH:-armv8-a}
case "${VOLNA_ANDROID_REPACK:-0}" in
    0) repack=OFF ;;
    1) repack=ON ;;
    *) echo 'Set VOLNA_ANDROID_REPACK to 0 or 1' >&2; exit 2 ;;
esac
case "$arch" in
    armv8-a|armv8.2-a+dotprod+fp16) ;;
    *) echo 'Set VOLNA_ARM_ARCH to armv8-a or armv8.2-a+dotprod+fp16' >&2; exit 2 ;;
esac
digest=81e1232e7d10e175aeb1fcde4457c8f560475883c227639f18e7a7d995039f19
[[ -f "$ndk/build/cmake/android.toolchain.cmake" ]] || { echo "Set ANDROID_NDK_HOME to Android NDK r29" >&2; exit 1; }
[[ -f "$src/metal/integrate.py" && -f "$src/wide/engine.cpp" ]] || { echo "Set VOLNA_SOURCE to Volna-AI" >&2; exit 1; }
[[ -f "$archive" && "$(shasum -a 256 < "$archive" | cut -d' ' -f1)" == "$digest" ]] || { echo "Expected verified llama.cpp b13368 archive" >&2; exit 1; }
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
src=$(cd "$src" && pwd -P)
key=$({
    echo "$digest $repack"
    shasum -a 256 "$here/prepare.py" "$src"/metal/{integrate,tree_cache,tree_conv}.py "$src"/metal/{shortlist,tree_conv,tree_mask,tree_slots}.inc "$src"/wide/{draft.h,engine.cpp}
} | shasum -a 256 | cut -d' ' -f1)
if [[ ! -d "$out/$key" ]]; then
    stage=$(mktemp -d "$out/stage.XXXXXXXX")
    tar -xzf "$archive" -C "$stage"
    python3 -B -I "$here/prepare.py" "$stage" "$src" "$repack"
    mv "$stage" "$out/$key"
fi
build="$out/build-$arch"
if [[ "$repack" == ON ]]; then build="$build-q4"; fi
cmake -S "$here" -B "$build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_static \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DVOLNA_SOURCE="$src" -DVOLNA_TREE="$out/$key" -DGGML_CPU_ARM_ARCH="$arch" \
    -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
    -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF -DGGML_CCACHE=OFF -DGGML_METAL=OFF \
    -DGGML_CPU_REPACK="$repack" -DGGML_LLAMAFILE=OFF -DGGML_CPU_KLEIDIAI=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_MTMD=OFF
cmake --build "$build" --target "${VOLNA_BUILD_TARGET:-volna}" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-6}"
if [[ "${VOLNA_BUILD_TARGET:-volna}" == volna ]]; then
    tools=("$ndk"/toolchains/llvm/prebuilt/*/bin)
    "${tools[0]}/llvm-strip" --strip-unneeded "$build/libvolna.so" -o "$out/libvolna.so"
    "${tools[0]}/llvm-readelf" -h -d "$out/libvolna.so" | grep -E 'Machine:|NEEDED'
    "${tools[0]}/llvm-nm" -D --defined-only "$out/libvolna.so" | grep Java_id_patternvo_volna_bench_Engine
    echo "$out/libvolna.so"
fi
