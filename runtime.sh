# Shared verified downloads, device checks and session lock.
BUILD=b13368
SOURCE_SHA=81e1232e7d10e175aeb1fcde4457c8f560475883c227639f18e7a7d995039f19
ARCHIVE=llama-$BUILD-bin-macos-arm64.tar.gz
ARCHIVE_SHA=615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c
TARGET=LFM3-1.7B-QAD-Q4_0.gguf
TARGET_REV=cd0c74c575b5c416f3011b5b4c298077f26ca8c2
TARGET_SHA=43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452
DRAFT=LFM3-1.7B-DFlash2-Q4_0.gguf
DRAFT_REV=d061c25fbbc1c516a1e0ff077e0195bf860d2277
DRAFT_SHA=21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707
CACHE="$HOME/Library/Application Support/Volna"
HOST=127.0.0.1
PORT=18473
MODE=standard
WIDE_DRAFT=0
DIRECT=0
FORCE_TREE=0
TREE_POLICY=auto
LAB=0
METAL_ACTION=off
CUSTOM=off
RETEST=0
CHECK=0
ECO=0
PID=
RUN=
LOCKED=0

die() { echo "Volna • $*" >&2; exit 1; }

compatible() {
    local major minor
    major=${1%%.*}
    minor=${1#*.}
    minor=${minor%%.*}
    (( major > 13 || (major == 13 && minor >= 3) ))
}

# Keep a single sequence in memory. Reserve RAM for macOS, apps and Metal.
profile() {
    MEMORY=$1
    THREADS=$2
    if (( MEMORY < 8 )); then die "Volna requires at least 8 GB of unified memory."; fi
    if (( THREADS < 1 )); then THREADS=4; fi
    if (( THREADS > 8 )); then THREADS=8; fi
    UBATCH=512
    if (( MEMORY < 16 )); then
        CONTEXT=4096
        UBATCH=128
    elif (( MEMORY < 24 )); then
        CONTEXT=8192
        UBATCH=256
    elif (( MEMORY < 32 )); then
        CONTEXT=16384
    else
        CONTEXT=32768
    fi
    if (( ECO )); then
        if (( THREADS > 2 )); then THREADS=2; fi
        CONTEXT=4096
        UBATCH=128
    fi
}

detect_mac() {
    [[ $(uname -s) == Darwin ]] || die "Volna requires a Mac with Apple silicon running macOS 13.3 or later."
    [[ $(sysctl -n hw.optional.arm64 2>/dev/null) == 1 ]] || die "Volna requires a Mac with Apple silicon."
    compatible "$(sw_vers -productVersion)" || die "Update to macOS 13.3 or later."
    CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")
    # Only use simple display characters in the generated JSON.
    CHIP=$(printf '%s' "$CHIP" | LC_ALL=C tr -cd 'a-zA-Z0-9 ._+-')
    local bytes cores
    bytes=$(sysctl -n hw.memsize)
    cores=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 4)
    if pmset -g 2>/dev/null | grep -Eq '^[[:blank:]]*lowpowermode[[:blank:]]+1'; then ECO=1; fi
    profile "$((bytes / 1073741824))" "$cores"
}

digest_ok() {
    local digest
    [[ -f $1 ]] || return 1
    digest=$(shasum -a 256 < "$1") || return 1
    [[ ${digest%% *} == "$2" ]]
}

fetch() {
    local file="$CACHE/$1" partial="$CACHE/$1.part" sha="$2" url="$3"
    if digest_ok "$file" "$sha"; then return 0; fi
    echo "Downloading $1 • $4"
    # Resume a partial transfer. A mirror may not support Range, in which
    # case restart the transfer. Never execute or load an unverified file.
    if ! digest_ok "$partial" "$sha"; then
        local rc=0
        curl -q -fL --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 20 \
            --speed-time 90 --speed-limit 512 -C - -o "$partial" -# "$url" || rc=$?
        if (( rc == 33 )); then
            rc=0
            curl -q -fL --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 20 \
                --speed-time 90 --speed-limit 512 -o "$partial" -# "$url" || rc=$?
        fi
        if (( rc != 0 )); then die "Could not download $1. Check your network connection and free disk space, then try again."; fi
        if ! digest_ok "$partial" "$sha"; then
            rm -f "$partial"
            die "Checksum mismatch for $1. Volna discarded the download. Please try again."
        fi
    fi
    mv -f "$partial" "$file"
}

fetch_source() {
    fetch "llama.cpp-$BUILD.tar.gz" "$SOURCE_SHA" \
        "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/$BUILD" "41 MB"
}

fetch_models() {
    fetch "$TARGET" "$TARGET_SHA" "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/$TARGET_REV/$TARGET" "1.05 GB"
    if [[ $MODE == dflash || $WIDE_DRAFT == 1 ]]; then
        fetch "$DRAFT" "$DRAFT_SHA" "https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/$DRAFT_REV/$DRAFT" "232 MB"
    fi
}

cleanup() {
    if [[ -n $PID ]]; then
        kill -TERM "$PID" 2>/dev/null || :
        wait "$PID" 2>/dev/null || :
    fi
    # This per-launch private directory holds only the verified extracted
    # binary, transient server log and a copy of the static interface.
    if [[ -n $RUN && $RUN == "$CACHE"/session.* ]]; then rm -rf "$RUN"; fi
    if (( LOCKED )); then
        rm -f "$CACHE/active/pid"
        rmdir "$CACHE/active" 2>/dev/null || :
    fi
}

lock_session() {
    mkdir -p "$CACHE"
    local lock="$CACHE/active" owner=
    if ! mkdir "$lock" 2>/dev/null; then
        if [[ -f $lock/pid ]]; then owner=$(cat "$lock/pid"); fi
        if [[ $owner =~ ^[1-9][0-9]*$ ]] && ! kill -0 "$owner" 2>/dev/null; then
            rm -f "$lock/pid"
            rmdir "$lock" && mkdir "$lock" || die "Could not start a new session."
        else
            die "Another session is running. Press Ctrl+C in its terminal window to stop it."
        fi
    fi
    LOCKED=1
    echo "$$" > "$lock/pid"
    RUN=$(mktemp -d "$CACHE/session.XXXXXXXX")
}

tune_metal() {
    /bin/bash "$ROOT/metal/tune.sh" "$RUN" "$MODE" "$CONTEXT" "$THREADS" "$UBATCH" "$ECO" "$RETEST" "$METAL_ACTION" "$CHIP" "$MEMORY" "$FORCE_TREE" "$TREE_POLICY"
}

fetch_prompts() {
    local rev=b305693a3f755067115fb492c928d9eb4b2a94d5
    local base="https://raw.githubusercontent.com/rothenberger01/lfm3-m4-lab/$rev/comparison"
    mkdir "$RUN/lab"
    fetch "lab-$rev-prompts.json" eab8f3e1cde1776cc1021f57f2ffd4ee7b702b5b4e04e05c2782e81610fe81c4 "$base/prompts.json" "30 KB"
    cp "$CACHE/lab-$rev-prompts.json" "$RUN/lab/prompts.json"
    if [[ $MODE == wide && $WIDE_DRAFT == 0 ]]; then return; fi
    fetch "lab-$rev-plan.json" 0b9107ff85c93984c3445d4fe539f6551e301d7134eeee2bddd99a97fe6cc438 "$base/plan.json" "2 KB"
    cp "$CACHE/lab-$rev-plan.json" "$RUN/lab/plan.json"
}
