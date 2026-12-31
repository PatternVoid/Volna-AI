#!/bin/bash
# Local build and CPU comparisons. Submit only the validated summary unless --local.
set -euo pipefail
umask 077
ROOT=$(cd "$(dirname "$0")" && pwd -P)
. "$ROOT/runtime.sh"
CACHE=${VOLNA_CACHE:-"${XDG_CACHE_HOME:-$HOME/.cache}/volna"}
MODE=wide
WIDE_DRAFT=1
backend=auto
action=check
policy=8
cpu_action=()
mode=text
variant=original
pin=0
card=0
local_only=0
if [[ ${1:-} == --send ]]; then
    [[ $# == 2 ]] || die "Use --send FILE.share.json alone."
    exec python3 -I -B "$ROOT/wide/linux_share.py" --send "$2"
fi
extra=()
shortlist=0
head4=0
vnni=0
while (( $# )); do
    arg=$1
    shift
    case "$arg" in
        --cpu) backend=cpu ;;
        --heretic) variant=heretic ;;
        --cuda) backend=cuda ;;
        --lab) action=lab ;;
        --local) local_only=1 ;;
        --tree8) policy=8 ;;
        --tree15) policy=15 ;;
        --adaptive) policy=0 ;;
        --linear|--linear4|--diagnostic) extra+=("$arg") ;;
        --compact) pin=1 ;;
        --card) card=1 ;;
        --tune) cpu_action+=(--tune) ;;
        --original|--greedy) cpu_action+=(--greedy) ;;
        --ask)
            [[ $# -gt 0 && -n $1 ]] || die "Enter a prompt after --ask."
            cpu_action+=("--ask=$1")
            shift ;;
        --code) mode=code ;;
        --shortlist) shortlist=1 ;;
        --vnni) vnni=1 ;;
        --check-vnni) vnni=check ;;
        --head4) head4=1 ;;
        --check-head4) head4=check ;;
        --build-only) action=build ;;
        --map) action=map ;;
        -h|--help)
            echo "bash Ubuntu.command [--cpu|--cuda] [--heretic] [--build-only|--map|--lab]"
            echo "  [--tree8|--tree15|--adaptive] [--linear] [--linear4] [--shortlist] [--head4|--check-head4] [--vnni|--check-vnni]"
            echo "  [--compact] [--diagnostic] [--card] · CPU chat · --tune or --ask 'question' [--code] [--original]"
            echo "The default run tests 8 tasks once and checks Wide80. Use --lab for four rounds."
            echo "CPU checks and --lab submit verified metrics to https://volna.patternvo.id for review."
            echo "Use --local to skip both upload requests or --send FILE.share.json to retry."
            exit 0 ;;
        *) die "Unknown argument $arg" ;;
    esac
done
if (( card )); then
    [[ $backend != cuda && ( $action == check || $action == lab ) && $head4 != check && $vnni != check &&
       ${#cpu_action[@]} == 0 && " ${extra[*]} " != *" --diagnostic "* ]] ||
        die "A benchmark card requires a standard CPU benchmark."
    backend=cpu
fi
if (( ${#cpu_action[@]} )); then
    if [[ " ${cpu_action[*]} " == *" --greedy "* || $mode == code ]]; then
        [[ " ${cpu_action[*]} " == *" --ask="* ]] || die "--original and --code require --ask."
    fi
    [[ $action == check && $backend != cuda && $policy == 8 && $head4 != check && $vnni != check && ${#extra[@]} == 0 ]] ||
        die "Use --tune and --ask with --cpu and the default tree settings. Omit diagnostic options."
    backend=cpu
elif [[ $mode == code ]]; then
    die "--code requires --ask."
fi
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die "This command requires Linux x86-64. On a Mac, use Volna.command."
for tool in cmake c++ python3 shasum curl tar; do
    command -v "$tool" >/dev/null || die "Missing command $tool"
done
if [[ $backend == auto ]]; then
    backend=cpu
    if command -v nvcc >/dev/null && nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then backend=cuda; fi
fi
submit_cpu=0
if [[ $backend == cpu && ( $action == check || $action == lab ) && ${#cpu_action[@]} == 0 &&
      $head4 != check && $vnni != check && " ${extra[*]} " != *" --diagnostic "* ]]; then
    submit_cpu=1
    if (( local_only == 0 )); then
        echo "Verified CPU benchmarks automatically send processor model, threads, settings, weight variant,"
        echo "token counts and timings to https://volna.patternvo.id for review and private Telegram notification."
        echo "No prompts, responses or raw reports. Use --local to disable submission."
    fi
fi
cuda=OFF
if [[ $backend == cuda ]]; then
    [[ $policy == 8 && $shortlist == 0 && $head4 == 0 && $vnni == 0 && $pin == 0 ]] || die "Advanced options require --cpu."
    command -v nvcc >/dev/null || die "CUDA requires nvcc."
    cuda=ON
fi
echo "Volna · Linux $(uname -m) · $backend · llama.cpp $BUILD"
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
lock_session
fetch_source
dir="$CACHE/build-$backend-$(uname -m)"
src="$dir/llama.cpp-$BUILD"
# Reuse native objects when only the worker changes.
key=$({ echo "$SOURCE_SHA"; cat "$ROOT"/metal/*.{py,inc,metal}; } | shasum -a 256 | cut -d' ' -f1)
if [[ ! -e $src/volna-key || $(cat "$src/volna-key") != "$key" ]]; then
    mkdir -p "$dir"
    tar -xzf "$CACHE/llama.cpp-$BUILD.tar.gz" -C "$RUN"
    python3 -B "$ROOT/metal/integrate.py" "$RUN/llama.cpp-$BUILD" --wide
    if [[ -d $src ]]; then mv "$src" "$RUN/previous"; fi
    mv "$RUN/llama.cpp-$BUILD" "$src"
    echo "$key" > "$src/volna-key"
fi
cmake -S "$ROOT/wide" -B "$dir/build" -DCMAKE_BUILD_TYPE=Release -DVOLNA_LLAMA="$src" -DGGML_CUDA="$cuda" -DGGML_NATIVE=ON
cmake --build "$dir/build" --target volna-wide --parallel "${VOLNA_JOBS:-4}"
engine="$dir/build/volna-wide"
echo "Build complete · $engine"
if [[ $action == build ]]; then exit 0; fi
fetch_models
profile=cpu-profile
if [[ $variant == heretic ]]; then
    python3 -I -B "$ROOT/macbench/variants.py" "$CACHE" text
    TARGET=heretic/text.gguf
    profile=heretic-cpu-profile
fi
unset VOLNA_DRAFT_IDS VOLNA_CPU_HEAD4
if (( pin )); then
    export OMP_PROC_BIND=close OMP_PLACES=cores
fi
if [[ $shortlist == 1 ]]; then
    . "$ROOT/wide/launch.sh"
    PY=python3
    prepare_draft_vocab
    [[ -s $RUN/draft.ids ]] || die "The requested vocabulary shortlist is unavailable."
    export VOLNA_DRAFT_IDS="$RUN/draft.ids"
fi
export VOLNA_CPU_HEAD4="$head4" VOLNA_CPU_VNNI="$vnni"
if (( ${#cpu_action[@]} )); then
    python3 -B "$ROOT/wide/cpu.py" "$engine" "$CACHE/$TARGET" "$CACHE/$DRAFT" "$CACHE/$profile.json" \
        --threads "${VOLNA_THREADS:-16}" --mode "$mode" "${cpu_action[@]}"
    exit 0
fi
fetch_prompts
mkdir -p "$CACHE/reports"
report="$CACHE/reports/linux-$(date -u +%Y%m%dT%H%M%SZ)-$backend-$$.json"
echo "Report · $report"
python3 -B "$ROOT/wide/portable.py" "$engine" "$CACHE/$TARGET" "$CACHE/$DRAFT" "$RUN/lab" "$report" \
    --backend "$backend" --variant "$variant" --action "$action" --threads "${VOLNA_THREADS:-4}" --draft-width "$policy" "${extra[@]}"
if (( card )); then
    python3 -B "$ROOT/wide/cpu_card.py" "$report" > "$RUN/card.md"
    mv "$RUN/card.md" "${report%.json}.md"
    cat "${report%.json}.md"
    echo "Benchmark card · ${report%.json}.md"
fi

if (( submit_cpu )); then
    flags=()
    if (( local_only )); then flags+=(--local); fi
    python3 -I -B "$ROOT/wide/linux_share.py" --report "$report" "${flags[@]}"
fi
