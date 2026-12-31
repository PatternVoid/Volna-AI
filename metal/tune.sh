#!/bin/bash
# Runs in a child shell of Start.command while the session lock is held.
# A nonzero exit keeps the original, verified release server selected.
set -eu
set -o pipefail
umask 077
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
. "$ROOT/runtime.sh"
RUN=$1
MODE=$2
CONTEXT=$3
THREADS=$4
UBATCH=$5
ECO=$6
RETEST=$7
ACTION=$8
CHIP=$9
MEMORY=${10}
FORCE_TREE=${11:-0}
TREE_POLICY=${12:-8}
M="$ROOT/metal"

CMAKE_SHA=be9f3faeeaf7921cc2d77cea711dd5e6f72c63af2810cacd9205b3ce8d1593c9
CMAKE_NAME=cmake-3.31.10-macos-universal
REPORTS="$CACHE/metal/reports"

# No package manager, global installation or administrator privileges.
get_cmake() {
    if command -v cmake >/dev/null && cmake --version | awk 'NR==1{split($3,a,"."); exit !(a[1]>3 || a[1]==3 && a[2]>=24)}'; then
        CMAKE=$(command -v cmake)
    else
        fetch "$CMAKE_NAME.tar.gz" "$CMAKE_SHA" \
            "https://github.com/Kitware/CMake/releases/download/v3.31.10/$CMAKE_NAME.tar.gz" "56 МБ"
        tar -xzf "$CACHE/$CMAKE_NAME.tar.gz" -C "$RUN"
        CMAKE="$RUN/$CMAKE_NAME/CMake.app/Contents/bin/cmake"
    fi
}

build_engine() {
    local src="$RUN/llama.cpp-$BUILD" jobs=4
    if (( MEMORY < 16 || ECO )); then jobs=2; fi
    fetch_source
    tar -xzf "$CACHE/llama.cpp-$BUILD.tar.gz" -C "$RUN"
    get_cmake
    local artifact media=OFF
    if [[ $ACTION == media ]]; then media=ON; fi
    if [[ $MODE == wide ]]; then
        "$PY" -B "$M/integrate.py" "$src" --wide
        echo "Собираю Wide с ядрами Metal для линейной проверки и дерева. Это может занять несколько минут."
        "$CMAKE" -S "$ROOT/wide" -B "$RUN/build" -G "Unix Makefiles" \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DVOLNA_LLAMA="$src" -DVOLNA_MEDIA="$media"
        "$CMAKE" --build "$RUN/build" --target volna-wide --parallel "$jobs"
        artifact="$RUN/build/volna-wide"
    else
        "$PY" -B "$M/integrate.py" "$src"
        echo "Собираю llama-server для Apple Silicon. Это может занять несколько минут."
        "$CMAKE" -S "$src" -B "$RUN/build" -G "Unix Makefiles" \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
            -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
            -DGGML_CCACHE=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
            -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF \
            -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF
        "$CMAKE" --build "$RUN/build" --target llama-server --parallel "$jobs"
        artifact="$RUN/build/bin/llama-server"
    fi
    cp "$artifact" "$BIN.tmp"
    chmod 700 "$BIN.tmp"
    if [[ $MODE != wide ]]; then "$BIN.tmp" --version; fi
    mv -f "$BIN.tmp" "$BIN"
    shasum -a 256 < "$BIN" | cut -d' ' -f1 > "$BIN.sha256"
}

validate() {
    echo "Проверка ядер Metal на GPU…"
    xcrun --sdk macosx clang++ -arch arm64 -std=c++17 -O3 -fobjc-arc \
        -framework Foundation -framework Metal "$M/check.mm" -o "$RUN/check"
    if [[ $MODE == wide ]]; then
        "$RUN/check" "$M/kernels.metal" "$M/wide.metal" "$M/tree_conv.metal"
    else
        "$RUN/check" "$M/kernels.metal"
    fi
}

if ! xcode-select -p >/dev/null 2>&1 || ! xcrun --find clang++ >/dev/null 2>&1; then
    die "Для сборки нужны инструменты Apple. Команда установки в Терминале — xcode-select --install"
fi
if [[ $ACTION == check ]]; then
    validate
    exit 0
fi
PY=$(command -v python3 || true)
if [[ -z $PY ]] || ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))'; then
    die "Для сравнения нужен Python 3.9 или новее."
fi

# Invalidate the local binary and its qualification when the hardware, OS,
# toolchain, implementation or the acceptance tests change.
key=$({
    printf '%s\n' "$BUILD" "$SOURCE_SHA" "$CHIP" "$MEMORY" "$TARGET_SHA" "$DRAFT_SHA"
    sw_vers -buildVersion
    xcrun clang++ --version
    cat "$ROOT/runtime.sh" "$M"/{kernels.metal,dispatch.inc,integrate.py,check.mm,tune.sh,compare.py}
    if [[ $MODE == wide ]]; then
        cat "$M"/{wide.metal,shortlist.inc,tree_cache.py,tree_mask.inc,tree_slots.inc,tree_conv.py,tree_conv.inc,tree_conv_dispatch.inc,tree_conv.metal}
        cat "$ROOT/wide/"{engine.cpp,verify.h,draft.h,direct.h,tree.h,branch_policy.h,hybrid.h,omni_next.h,qualify.py,m4.py,gpu.py,predict.py,app.py,vocab.py,CMakeLists.txt}
        if [[ $ACTION == media ]]; then cat "$ROOT/wide/media.h"; fi
    fi
} | shasum -a 256 | cut -d' ' -f1)
DIR="$CACHE/metal/$key"
mkdir -p "$DIR" "$REPORTS"
if [[ $MODE == wide ]]; then
    BIN="$DIR/volna-wide"
    DEST="$RUN/volna-wide"
else
    BIN="$DIR/llama-server"
    DEST="$RUN/volna-server"
fi
validated=0
if [[ ! -x $BIN || ! -f $BIN.sha256 ]] || ! digest_ok "$BIN" "$(cat "$BIN.sha256")"; then
    validate | tee "$DIR/validation.log"
    validated=1
    build_engine
    RETEST=1
fi

if [[ $MODE == wide && ( $ACTION == build || $ACTION == media ) ]]; then
    cp "$BIN" "$DEST"
    digest_ok "$DEST" "$(cat "$BIN.sha256")"
    exit 0
fi
profile_id="$MODE-$CONTEXT-$THREADS-$UBATCH-$ECO"
draft_ids=
if [[ $MODE == wide && -s $RUN/draft.ids ]]; then
    draft_ids="$RUN/draft.ids"
    profile_id="$profile_id-$(shasum -a 256 < "$draft_ids" | cut -c1-16)"
fi
# The binary is the same, but a forced tree must never reuse an automatic choice.
if (( FORCE_TREE )); then
    profile_id="$profile_id-tree"
    if [[ $TREE_POLICY != 8 ]]; then profile_id="$profile_id-$TREE_POLICY"; fi
fi
stamp="$DIR/$profile_id.decision"
binary_hash=$(cat "$BIN.sha256")
if [[ $MODE == wide && -f $stamp ]] && ! digest_ok "$(sed -n '3p' "$stamp")" "$(sed -n '4p' "$stamp")"; then
    # Widths and per-task kernel decisions are part of the signed-off result.
    RETEST=1
fi
if (( ! RETEST )) && [[ -f $stamp ]] && [[ $(sed -n '1p' "$stamp") == "$binary_hash" ]]; then
    echo "Использую проверку для этого Mac и профиля. Повторить можно с --retest."
    result=$(sed -n '2p' "$stamp")
    report=$(sed -n '3p' "$stamp")
    echo "Отчёт • $report"
else
    # A failed retest must not silently reactivate an earlier configuration.
    : > "$stamp"
    if (( ! validated )); then validate | tee "$DIR/validation.log"; fi
    report="$REPORTS/$(date -u +%Y%m%dT%H%M%SZ)-$profile_id-$$.json"
    args=(--model "$CACHE/$TARGET" --threads "$THREADS" --context "$CONTEXT" --ubatch "$UBATCH" --output "$report")
    if [[ $MODE == wide ]]; then
        checker="$ROOT/wide/qualify.py"
        args+=(--engine "$BIN" --draft "$CACHE/$DRAFT" --tree --width-policy "$TREE_POLICY")
        if (( FORCE_TREE )); then args+=(--force-tree); fi
        echo "Сравниваю деревья DFlash2 ($TREE_POLICY) и линейные продолжения для текста и кода."
    else
        checker="$M/compare.py"
        args+=(--server "$BIN")
        if [[ $MODE == dflash ]]; then args+=(--draft "$CACHE/$DRAFT"); fi
        if (( ECO )); then args+=(--eco); fi
        echo "Сравнение на трёх задачах. Оставьте питание и нагрузку без изменений."
    fi
    echo "Отчёт • $report"
    if [[ $MODE == wide ]]; then printf '%s\n' "$report" > "$RUN/qualification-path"; fi
    result=0
    env -i HOME="$HOME" PATH=/usr/bin:/bin:/usr/sbin:/sbin TMPDIR="${TMPDIR:-/tmp}" PYTHONUTF8=1 \
        VOLNA_CHIP="$CHIP" VOLNA_RAM="$MEMORY" VOLNA_DRAFT_IDS="$draft_ids" "$PY" -B "$checker" "${args[@]}" || result=$?
    if [[ $result != 0 && $result != 2 ]]; then exit 1; fi
    printf '%s\n' "$binary_hash" "$result" "$report" > "$stamp.tmp"
    if [[ $MODE == wide ]]; then shasum -a 256 < "$report" | cut -d' ' -f1 >> "$stamp.tmp"; fi
    mv -f "$stamp.tmp" "$stamp"
fi
if [[ $MODE == wide ]]; then printf '%s\n' "$report" > "$RUN/qualification-path"; fi
if [[ $result != 0 ]]; then exit 2; fi
cp "$BIN" "$DEST"
digest_ok "$DEST" "$binary_hash"
