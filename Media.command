#!/bin/bash
# Local Apple Silicon CLI. Only the benchmark writes a report.
set -eu
set -o pipefail
umask 077
ROOT=$(cd "$(dirname "$0")" && pwd -P)
. "$ROOT/runtime.sh"
. "$ROOT/wide/launch.sh"
. "$ROOT/wide/media_models.sh"
usage() {
    echo 'bash Media.command vl|omni [--heretic] [--rounds 1|2|4] [--warm-media] [--cap 96] [--card]'
    echo 'bash Media.command vl|omni [--heretic] [--direct] [--tree8|--tree15|--adaptive|--original] [--cap 256] --ask "Question" FILE...'
    echo 'bash Media.command vl|omni [--tree-cost-ratio 1.34] --chat FILE...'
    echo 'VL and Omni accept images. Omni also accepts audio. Both respond in text. List files after all options.'
}
case "${1:-}" in
    vl|omni) family=$1; shift ;;
    ''|-h|--help) usage; exit 0 ;;
    *) usage >&2; exit 1 ;;
esac
MODE=wide
METAL_ACTION=media
WIDE_DRAFT=0
CONTEXT=4096
THREADS=4
UBATCH=512
rounds=
warm=0
card=0
cap=
ratio=1.34
policy=
task=bench
variant=original
while (( $# )); do
    case "$1" in
        --original|--greedy) policy=greedy ;;
        --tree8|--tree15|--adaptive) policy=${1#--} ;;
        --cap|--rounds|--tree-cost-ratio)
            (( $# > 1 )) || die "Provide a value for $1."
            case "$1" in
                --cap) cap=$2 ;;
                --rounds) rounds=$2 ;;
                --tree-cost-ratio) ratio=$2 ;;
            esac
            shift ;;
        --warm-media) warm=1 ;;
        --heretic) variant=heretic ;;
        --direct) DIRECT=1 ;;
        --card) card=1 ;;
        --ask)
            [[ -n ${2:-} ]] || die "Provide a question."
            task=ask; question=$2; shift 2; break ;;
        --chat) task=chat; shift; break ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument $1" ;;
    esac
    shift
done
weights=draft
if [[ $task == bench ]]; then
    (( ! DIRECT )) || die "Direct requires --ask or --chat."
    [[ -z $policy ]] || die "Select a single mode only with --ask or --chat."
    case ${rounds:-1} in 1|2|4) ;; *) die "Choose 1, 2 or 4 rounds." ;; esac
else
    [[ -z $rounds && $warm == 0 && $card == 0 ]] || die "--rounds, --card and --warm-media are benchmark options only."
    if [[ ${1:-} == -- ]]; then shift; fi
    (( $# >= 1 && $# <= 4 )) || die "Provide one to four input files."
    for f in "$@"; do
        [[ -f $f && -r $f ]] || die "Could not open $f."
        case "$f" in
            *.[Ww][Aa][Vv]|*.[Mm][Pp]3|*.[Ff][Ll][Aa][Cc]) [[ $family == omni ]] || die "Audio input requires Omni." ;;
        esac
    done
    if [[ $policy == greedy ]]; then weights=base; fi
fi
detect_mac
wide_requirements
"$PY" -I -B -c 'import sys; sys.exit(not (0 < float(sys.argv[1]) < float("inf") and int(sys.argv[3]) <= int(sys.argv[2]) <= 1024))' \
    "$ratio" "${cap:-96}" "$([[ $task == bench ]] && echo 16 || echo 1)" 2>/dev/null ||
    die "Check the tree cost ratio and token limit. Use 16–1024 tokens for benchmarks or 1–1024 for questions."
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
lock_session
fetch_media_models "$family" "$weights"
if [[ $variant == heretic ]]; then
    "$PY" -I -B "$ROOT/macbench/variants.py" "$CACHE" "$family"
    MM_MODEL="heretic/$family.gguf"
fi
echo "Volna • $CHIP • $MEMORY GB • $MM_MODEL"
if [[ $family == vl && $weights == draft && ${VOLNA_FULL_VOCAB:-0} != 1 ]]; then prepare_draft_vocab; fi
tune_metal
args=(--family "$family" --engine "$RUN/volna-wide" --model "$CACHE/$MM_MODEL" --mmproj "$CACHE/$MM_PROJ"
      --tree-cost-ratio "$ratio")
if [[ $weights == draft ]]; then args+=(--draft "$CACHE/$MM_DRAFT"); fi
if [[ $task == bench ]]; then
    script=media_bench
    mkdir -p "$CACHE/wide/reports"
    report="$CACHE/wide/reports/media-$family-$(date -u +%Y%m%dT%H%M%SZ)-$$.json"
    echo "Report • $report"
    args+=(--variant "$variant" --output "$report" --rounds "${rounds:-1}" --cap "${cap:-96}")
    if (( warm )); then args+=(--warm-media); fi
    if (( card )); then args+=(--card); fi
else
    script=media_query
    if (( DIRECT )); then
        echo "Direct • experimental retry after an explicit refusal"
        args+=(--direct)
    fi
    args+=(--policy "${policy:-tree8}" --cap "${cap:-256}")
    if [[ $task == ask ]]; then args+=("--ask=$question"); else args+=(--chat); fi
    args+=(-- "$@")
fi
clean=(env -i HOME="$HOME" PATH=/usr/bin:/bin:/usr/sbin:/sbin TMPDIR="${TMPDIR:-/tmp}" PYTHONUTF8=1)
if [[ -s $RUN/draft.ids ]]; then clean+=(VOLNA_DRAFT_IDS="$RUN/draft.ids"); fi
"${clean[@]}" "$PY" -B -s "$ROOT/wide/$script.py" "${args[@]}"
