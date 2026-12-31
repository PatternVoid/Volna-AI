#!/bin/bash
# Use the same verified public files and cache lock as Start.command.
set -euo pipefail
umask 077
unset CDPATH
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
. "$ROOT/runtime.sh"
. "$ROOT/wide/launch.sh"
[[ -n ${1:-} && ( $# == 1 || $# == 3 || $# == 4 ) ]] ||
    die 'Usage: bash macbench/install.sh CACHE_DIR [text|vl|omni original|heretic [WEIGHTS_DIR]]'
family=${2-text}
variant=${3-original}
case "$family" in
    text|vl) worker=engine; build=flow ;;
    omni) worker=omni-engine; build=omni ;;
    *) die "Choose text, vl or omni." ;;
esac
case "$variant" in
    original|heretic) ;;
    *) die "Choose original or heretic." ;;
esac
[[ $(uname -m) == arm64 ]] || die "Run Terminal on a Mac with Apple silicon without Rosetta."
detect_mac
wide_requirements
mkdir -p -- "$1"
OUT=$(cd "$1" && pwd -P)
[[ $OUT != / && $OUT != "$HOME" ]] || die "Choose a dedicated cache directory."
for entry in target.gguf draft.gguf 24576.ids "$worker" energy thermal sensors states; do
    [[ ! -d $OUT/$entry ]] || die "Installation blocked by an existing directory at $OUT/$entry."
done
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
lock_session
echo "Volna Benchmark • $CHIP • $MEMORY GB • $family • $variant"
if [[ $variant == heretic ]]; then
    # Confirm the exact result used by the paired comparison.
    case "$family" in
        text) local_sha=a9d884b3cd9911746a184178388ab9528f0ac28b4cbbeb61d92591d70b62d6e4 ;;
        vl) local_sha=6935fdc6a2624114914b874a44d9dfe1a8fc77523784356d5dd15ba3cd70212e ;;
        omni) local_sha=dfc89da1105247258ef935fa035c074ef39d7098985cda48301bcf73d5c24198 ;;
    esac
    weights=${4:-"$CACHE/heretic"}
    if [[ $weights == "$CACHE/heretic" && ! -f "$weights/$family.gguf" ]]; then
        if [[ $family == text ]]; then
            WIDE_DRAFT=0
            fetch_models
        else
            . "$ROOT/wide/media_models.sh"
            fetch_media_models "$family" base text-only
        fi
        "$PY" -I -B "$ROOT/macbench/variants.py" "$CACHE" "$family"
    fi
    [[ -f "$weights/$family.gguf" ]] || die "Heretic requires a local copy of $family.gguf in $weights."
    target_path="$(cd -- "$weights" && pwd -P)/$family.gguf"
    digest_ok "$target_path" "$local_sha" || die "Checksum mismatch for Heretic $family.gguf."
fi

if [[ $family == text ]]; then
    if [[ $variant == original ]]; then
        WIDE_DRAFT=1
        fetch_models
        target_path="$CACHE/$TARGET"
    else
        fetch "$DRAFT" "$DRAFT_SHA" "https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/$DRAFT_REV/$DRAFT" "232 MB"
    fi
    draft_path="$CACHE/$DRAFT"
else
    . "$ROOT/wide/media_models.sh"
    if [[ $variant == original ]]; then
        fetch_media_models "$family" draft text-only
        target_path="$CACHE/$MM_MODEL"
    else
        fetch_media_models "$family" draft draft-only
    fi
    draft_path="$CACHE/$MM_DRAFT"
fi
rev=2ac2333bb1f6509d193813f2d3620618c7a16dfc
freq="lfm3-$rev-freq.npy"
ids_sha=2481207881e6dcc9855f1acd8e7b45291d68abbe15387b4c1892ed9e677b90ac
if [[ $family != omni ]] && ! digest_ok "$OUT/24576.ids" "$ids_sha"; then
    fetch "$freq" ad0b5eac2e21c3e79fec0a35472c3db936a4771faa6681928bff1d40b9ea146a \
        "https://raw.githubusercontent.com/Liquid4All/lfm3-metal/$rev/token_freq_mix.npy" "1 MB"
    "$PY" -I -B - "$ROOT/wide" "$CACHE/$freq" "$RUN/24576.ids" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import vocab
vocab.COUNT = 24576
Path(sys.argv[3]).write_bytes(vocab.select(Path(sys.argv[2]).read_bytes()))
PY
    digest_ok "$RUN/24576.ids" "$ids_sha" || die "Checksum mismatch for the DFlash2 vocabulary."
    mv -f "$RUN/24576.ids" "$OUT/24576.ids"
fi

link_model() {
    [[ ! -e $OUT/$2 || -L $OUT/$2 ]] || die "The file $OUT/$2 already exists. Choose an empty directory."
    ln -s "$1" "$RUN/$2"
    mv -f "$RUN/$2" "$OUT/$2"
}
link_model "$target_path" target.gguf
link_model "$draft_path" draft.gguf

# Same pinned, user-local fallback as metal/tune.sh. CMake is needed only
# when the worker must be rebuilt, never to load a verified cached worker.
ensure_cmake() {
    if command -v cmake >/dev/null && cmake --version | awk 'NR==1 { split($3,a,"."); ok=a[1]>3 || (a[1]==3 && a[2]>=24) } END {exit !ok}'; then
        return
    fi
    local name=cmake-3.31.10-macos-universal
    fetch "$name.tar.gz" be9f3faeeaf7921cc2d77cea711dd5e6f72c63af2810cacd9205b3ce8d1593c9 \
        "https://github.com/Kitware/CMake/releases/download/v3.31.10/$name.tar.gz" "56 MB"
    tar -xzf "$CACHE/$name.tar.gz" -C "$RUN"
    export PATH="$RUN/$name/CMake.app/Contents/bin:$PATH"
}

# Every build consumes local source files plus the pinned upstream archive.
# Do not include checkout paths, timestamps, reports or private model files.
cd "$ROOT"
toolchain=$({ sw_vers -buildVersion; xcrun clang++ --version; xcrun --show-sdk-version; } | shasum -a 256)
key=$({
    printf '%s\n' "$SOURCE_SHA" "$toolchain"
    # Preserve the existing Flow cache key, and keep DSpark distinct.
    if [[ $build == omni ]]; then printf '%s\n' "$build"; fi
    LC_ALL=C shasum -a 256 experiments/native/build.sh wide/CMakeLists.txt wide/*.h wide/*.cpp \
        metal/*.py metal/*.metal metal/*.inc metal/*.h
} | shasum -a 256 | cut -d' ' -f1)
cached() {
    local file="$OUT/$1" expected="$2" source digest
    [[ -x $file && -f $file.stamp ]] || return 1
    read -r source digest < "$file.stamp" || return 1
    [[ $source == "$expected" ]] && digest_ok "$file" "$digest"
}
publish() {
    local file="$OUT/$1" digest
    digest=$(shasum -a 256 < "$RUN/$1" | cut -d' ' -f1)
    printf '%s %s\n' "$2" "$digest" > "$RUN/$1.stamp"
    chmod 700 "$RUN/$1"
    mv -f "$RUN/$1" "$file"
    mv -f "$RUN/$1.stamp" "$file.stamp"
}

if ! cached "$worker" "$key"; then
    fetch_source
    ensure_cmake
    jobs=5
    if (( MEMORY < 16 || ECO )); then jobs=2; fi
    echo "Building the Metal engine. This may take a few minutes on the first run."
    if ! CMAKE_BUILD_PARALLEL_LEVEL=$jobs /bin/bash experiments/native/build.sh "$RUN/native" "$build" \
            > "$RUN/build.log" 2>&1; then
        tail -n 28 "$RUN/build.log" >&2
        mv -f "$RUN/build.log" "$OUT/build.log"
        die "Build failed. See $OUT/build.log"
    fi
    mv "$RUN/native/build/volna-wide" "$RUN/$worker"
    publish "$worker" "$key"
else
    echo "Using the verified Metal build from cache."
fi

for name in sensors energy states thermal; do
    src="experiments/flow/$name.m"
    if [[ $name == thermal ]]; then src=experiments/fast/thermal.m; fi
    flags=(-framework Foundation)
    case "$name" in
        energy|states) flags+=(-lIOReport) ;;
        sensors) flags+=(-framework IOKit) ;;
    esac
    if [[ -f $src ]]; then
        key=$({ echo "$toolchain"; shasum -a 256 "$src"; } | shasum -a 256 | cut -d' ' -f1)
        if cached "$name" "$key"; then continue; fi
    fi
    if [[ -f $src ]] && xcrun clang -arch arm64 -O2 -fobjc-arc "${flags[@]}" \
            "$src" -o "$RUN/$name" 2> "$RUN/$name.log"; then
        publish "$name" "$key"
    else
        echo "The $name module is unavailable on this Mac. Continuing without its readings." >&2
        # Never use an old helper if this system can no longer build it.
        if [[ -f $OUT/$name.stamp && -f $OUT/$name ]]; then mv -f "$OUT/$name" "$RUN/$name.old"; fi
    fi
done
echo "Engine and models ready • $SECONDS s"
