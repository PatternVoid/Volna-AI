#!/bin/bash
# Build an arm64 iOS bundle. Physical device signing is a separate local step.
set -euo pipefail
umask 077
unset CDPATH
root=$(cd -- "$(dirname "$0")/.." && pwd -P)
src="$root"
ios="$root/ios"
out="$root/dist/Volna-iOS"
lib=${VOLNA_IOS_LIB_DIR:-"$out/lib"}
platform=${1:-iphonesimulator}
case "$platform" in
    iphonesimulator) triple=arm64-apple-ios17.0-simulator ;;
    iphoneos)
        : "${VOLNA_BUNDLE_ID:?Set VOLNA_BUNDLE_ID to your development app identifier. See ios/README.md}"
        triple=arm64-apple-ios17.0 ;;

    *) echo 'Usage: bash ios/build.sh [iphonesimulator | iphoneos]' >&2; exit 2 ;;
esac
/bin/bash "$ios/build-libs.sh" "$platform"
sdk=$(xcrun --sdk "$platform" --show-sdk-path)
dir="$out/$platform"
llama="$lib/llama.cpp-b13368"
# Never re-use a bundle which may have a previous embedded profile.
mkdir -p "$dir/cache"
temp=$(mktemp -d "$dir/stage.XXXXXXXX")
app="$temp/VolnaBench.app"
mkdir "$app"
# Rebuild the bridge for each architecture only when its inputs change.
key=$({ shasum -a 256 "$ios/build.sh" "$ios"/Bridge/* "$src"/wide/*.cpp "$src"/wide/*.h "$lib/$platform/libVolnaCore.a"; echo "$sdk"; } | shasum -a 256)
if [[ ! -s "$dir/Volna.o" || ! -f "$dir/bridge.hash" || "$(cat "$dir/bridge.hash")" != "$key" ]]; then
    xcrun --sdk "$platform" clang++ -target "$triple" -isysroot "$sdk" -std=c++17 -DNDEBUG -O3 -fno-modules \
        -I"$llama/include" -I"$llama/ggml/include" -I"$llama/vendor" -I"$src/wide" \
        -F"$sdk/System/Library/Frameworks/Accelerate.framework/Frameworks" \
        -c "$ios/Bridge/Volna.cpp" -o "$dir/Volna.o"
    echo "$key" > "$dir/bridge.hash"
fi
python3 -B -I "$ios/assets.py" "$src" "$app"
xcrun --sdk macosx swift -module-cache-path "$dir/icon-cache" "$ios/icon.swift" "$app"
xcrun --sdk "$platform" swiftc -target "$triple" -sdk "$sdk" -swift-version 5 -O -whole-module-optimization \
    -module-cache-path "$dir/cache" -module-name VolnaBench -parse-as-library \
    -import-objc-header "$ios/Bridge/Volna.h" "$ios"/App/*.swift \
    "$dir/Volna.o" "$lib/$platform/libVolnaCore.a" -lc++ \
    -framework Foundation -framework Metal -framework MetalKit -framework Accelerate \
    -Xlinker -dead_strip -o "$app/VolnaBench"
if [[ $platform == iphonesimulator ]]; then codesign --force --sign - "$app"; fi
python3 -IB - "$temp" "$dir" <<'PYTHON'
from pathlib import Path
import shutil, sys
stage, output = map(Path, sys.argv[1:])
old = output / "VolnaBench.app"
if old.is_dir() and (old / "VolnaBench").is_file():
    shutil.rmtree(old)
(stage / old.name).rename(old)
stage.rmdir()
PYTHON
echo "$dir/VolnaBench.app"
