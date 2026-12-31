# Sourced by runtime.sh only in --wide mode.
wide_requirements() {
    if ! xcode-select -p >/dev/null 2>&1 || ! xcrun --find clang++ >/dev/null 2>&1; then
        die "Wide requires the Apple Command Line Tools. Run xcode-select --install"
    fi
    PY=$(command -v python3 || true)
    if [[ -z $PY ]] || ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))'; then
        die "Wide requires Python 3.9 or later."
    fi
}

prepare_draft_vocab() {
    # Public frequency data, shared by all tasks. An offline installation
    # with just the two GGUFs can still use the original full DFlash2 head.
    local rev=2ac2333bb1f6509d193813f2d3620618c7a16dfc
    local digest=ad0b5eac2e21c3e79fec0a35472c3db936a4771faa6681928bff1d40b9ea146a
    local file="lfm3-$rev-freq.npy"
    if (fetch "$file" "$digest" "https://raw.githubusercontent.com/Liquid4All/lfm3-metal/$rev/token_freq_mix.npy" "1 MB") &&
       "$PY" -I -B "$ROOT/wide/vocab.py" "$CACHE/$file" "$RUN/draft.tmp"; then
        mv "$RUN/draft.tmp" "$RUN/draft.ids"
        echo "DFlash2 • frequent tokens and Cyrillic. LFM3 uses its full vocabulary."
    else
        echo "Token frequency table unavailable. DFlash2 will use its full vocabulary." >&2
    fi
}
