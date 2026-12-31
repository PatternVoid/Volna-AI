#!/bin/bash
# Build Volna's pinned Flow core for iOS and its arm64 simulator.
# Requires Xcode, Python 3, CMake 3.24+ and Ninja. No signing or network access.
set -euo pipefail
umask 077
unset CDPATH
root=$(cd -- "$(dirname "$0")/.." && pwd -P)
src="$root"
lib=${VOLNA_IOS_LIB_DIR:-"$root/dist/Volna-iOS/lib"}
archive=${VOLNA_LLAMA_ARCHIVE:-"$HOME/Library/Application Support/Volna/llama.cpp-b13368.tar.gz"}
digest=81e1232e7d10e175aeb1fcde4457c8f560475883c227639f18e7a7d995039f19
case "${1:-all}" in
    all) targets=(iphonesimulator iphoneos) ;;
    iphonesimulator|iphoneos) targets=("$1") ;;
    *) echo "Usage: bash ios/build-libs.sh [all|iphonesimulator|iphoneos]" >&2; exit 2 ;;
esac
if [[ ! -f "$src/metal/integrate.py" ]]; then
    echo "Missing metal/integrate.py. Use a complete Volna-AI checkout." >&2
    exit 1
fi
if [[ ! -f "$archive" || "$(shasum -a 256 < "$archive" | cut -d' ' -f1)" != "$digest" ]]; then
    echo "Expected the verified llama.cpp b13368 archive at $archive" >&2
    exit 1
fi

mkdir -p "$lib"
lib=$(cd "$lib" && pwd -P)
archive=$(cd "$(dirname "$archive")" && printf '%s/%s\n' "$PWD" "$(basename "$archive")")
llama="$lib/llama.cpp-b13368"

# Keep patch order in sync with the Flow branch of experiments/native/build.sh.
steps=(dspark_compact ffn fuse_conv shared_logits fuse_draft fuse_selector
       draft_cache native_head stream down gate recheck flow body parallel window)
cd "$src"
key=$({
    printf '%s\n' "$digest" "${steps[@]}"
    LC_ALL=C shasum -a 256 metal/*.py metal/*.metal metal/*.h metal/*.inc
} | shasum -a 256 | cut -d' ' -f1)

if [[ ! -e "$llama" ]]; then
    stage=$(mktemp -d "$lib/stage.XXXXXXXX")
    tar -xzf "$archive" -C "$stage"
    tree="$stage/llama.cpp-b13368"
    python3 -B metal/integrate.py "$tree" --wide
    for step in "${steps[@]}"; do
        python3 -B "metal/$step.py" "$tree"
    done
    printf '%s\n' "$key" > "$tree/.volna-ios"
    mv "$tree" "$llama"
    rmdir "$stage"
elif [[ ! -f "$llama/.volna-ios" || "$(cat "$llama/.volna-ios")" != "$key" ]]; then
    echo "The existing source cache uses different patches. Rebuild in a fresh VOLNA_IOS_LIB_DIR." >&2
    exit 1
fi

# Route only the simulator's CPU graph through the portable convolution
# and cache row ordering. The device keeps the fused Metal implementation.
python3 -B - "$llama/src" <<'PY'
from pathlib import Path
import sys
src = Path(sys.argv[1])
for name, before, after, count in [
    ('models/lfm-base.cpp', '#ifdef __APPLE__', '#if defined(__APPLE__) && !TARGET_OS_SIMULATOR', 3),
    ('llama-kv-cache.cpp', '#if !defined(__APPLE__)', '#if !defined(__APPLE__) || TARGET_OS_SIMULATOR', 1)
]:
    dest = src / name
    code = dest.read_text()
    if code.count(after) == count:
        continue
    if code.count(before) != count:
        raise SystemExit(f"Unexpected simulator patch context in {name}")
    dest.write_text('#include <TargetConditionals.h>\n' + code.replace(before, after))
PY

for sdk in "${targets[@]}"; do
    out="$lib/$sdk"
    cmake -S "$llama" -B "$out" -G Ninja \
        -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_SYSTEM_PROCESSOR=arm64 \
        -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 \
        -DCMAKE_OSX_SYSROOT="$sdk" -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
        -DGGML_ACCELERATE=ON -DGGML_BLAS=ON -DGGML_CCACHE=OFF \
        -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
        -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_BUILD_MTMD=OFF
    cmake --build "$out" --target llama --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-5}"
    gg="$out/ggml/src"
    # GGML includes a few intentionally empty objects for other CPU families.
    xcrun --sdk "$sdk" libtool -static -no_warning_for_no_symbols -o "$out/libVolnaCore.a" \
        "$out/src/libllama.a" "$gg/libggml.a" "$gg/libggml-base.a" \
        "$gg/libggml-cpu.a" "$gg/ggml-metal/libggml-metal.a" "$gg/ggml-blas/libggml-blas.a"
    xcrun lipo -verify_arch arm64 "$out/libVolnaCore.a"
    echo "$out/libVolnaCore.a"
done
