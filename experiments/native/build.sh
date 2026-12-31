#!/bin/bash
# Each variant gets its own source tree, worker sources and build directory.
set -euo pipefail
umask 077
unset CDPATH
if [[ $# != 2 || ! "$2" =~ ^(teacher|stream|packed|matrix|fast|fast-lab|stride|stride-lab|omni|omni-ru|omni-next|flow|flow-lab|flow3)$ ]]; then
    echo "Usage: bash experiments/native/build.sh NEW_DIR teacher|stream|packed|matrix|fast|fast-lab|stride|stride-lab|omni|omni-ru|omni-next|flow|flow-lab|flow3" >&2
    exit 2
fi
variant=$2
case "$variant" in
    flow-lab|flow3) set -- "$1" flow ;;
    omni-next) set -- "$1" omni ;;
esac
if [[ -z "$1" || -e "$1" || -L "$1" ]]; then
    echo "Укажите новый каталог для сборки." >&2
    exit 2
fi
archive="$HOME/Library/Application Support/Volna/llama.cpp-b13368.tar.gz"
if [[ "$(shasum -a 256 < "$archive" | cut -d' ' -f1)" != 81e1232e7d10e175aeb1fcde4457c8f560475883c227639f18e7a7d995039f19 ]]; then
    echo "Не удалось проверить SHA-256 архива llama.cpp b13368." >&2
    exit 1
fi
mkdir -- "$1"
work=$(cd -- "$1" && pwd -P)
cd "$(dirname "$0")/../.."
tar -xzf "$archive" -C "$work"
src="$work/llama.cpp-b13368"
mkdir "$work/wide"
cp wide/*.h wide/*.cpp wide/CMakeLists.txt "$work/wide/"

python3 -B metal/integrate.py "$src" --wide
for step in dspark_compact ffn fuse_conv shared_logits fuse_draft fuse_selector; do
    python3 -B "metal/$step.py" "$src"
done
if [[ "$2" == teacher ]]; then
    python3 -B experiments/native/samples.py "$src" "$work/wide"
else
    for step in draft_cache native_head stream; do
        python3 -B "metal/$step.py" "$src"
    done
    if [[ "$2" == packed ]]; then
        python3 -B metal/pack.py "$src"
    elif [[ "$2" == matrix || "$2" == fast || "$2" == fast-lab || "$2" == stride || "$2" == stride-lab || "$2" == omni || "$2" == omni-ru || "$2" == flow ]]; then
        python3 -B metal/down.py "$src"
        python3 -B metal/gate.py "$src"
        if [[ "$2" == omni || "$2" == omni-ru ]]; then
            python3 -B metal/solo.py "$src"
            python3 -B metal/core.py "$src"
            python3 -B metal/core_ffn.py "$src"
            python3 -B metal/recheck.py "$src"
        elif [[ "$2" == fast-lab ]]; then
            for step in reuse join recheck locality duo head2; do
                python3 -B "metal/$step.py" "$src"
            done
        elif [[ "$2" != matrix ]]; then
            python3 -B metal/recheck.py "$src"
            if [[ "$2" == flow ]]; then
                for step in flow body parallel window; do
                    python3 -B "metal/$step.py" "$src"
                done
            fi
            if [[ "$2" == stride-lab ]]; then
                python3 -B metal/layers.py "$src"
                python3 -B metal/tile8.py "$src"
            fi
            if [[ "$2" == stride || "$2" == stride-lab ]]; then
                python3 -B metal/panel.py "$src"
            fi
        fi
    fi
fi

if [[ "$variant" == flow3 ]]; then
    python3 -B metal/pass3.py "$src"
fi
if [[ "$variant" == flow-lab ]]; then
    python3 -B metal/flow8.py "$src"
    python3 -B metal/flow8_alt.py "$src"
fi
if [[ "$variant" == flow-lab || "$variant" == omni-next ]]; then
    python3 -B metal/replay.py "$src"
fi

cmake -S "$work/wide" -B "$work/build" -G "Unix Makefiles" \
    -DCMAKE_APPLE_SILICON_PROCESSOR=arm64 -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DVOLNA_LLAMA="$src" -DVOLNA_MEDIA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/build" --target volna-wide -j "${CMAKE_BUILD_PARALLEL_LEVEL:-5}"
test -x "$work/build/volna-wide"
printf '%s\n' "$work/build/volna-wide"
