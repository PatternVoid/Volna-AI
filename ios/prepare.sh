#!/bin/bash
# Fill the same stock cache as the Mac installer. No Mac benchmark or upload.
set -euo pipefail
umask 077
unset CDPATH
ROOT=$(cd -- "$(dirname "$0")/.." && pwd -P)
. "$ROOT/runtime.sh"
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
lock_session
WIDE_DRAFT=1
fetch_source
fetch_models

# Keep this shortlist and its SHA-256 in sync with macbench/install.sh.
rev=2ac2333bb1f6509d193813f2d3620618c7a16dfc
freq="lfm3-$rev-freq.npy"
ids="$CACHE/macbench/24576.ids"
digest=2481207881e6dcc9855f1acd8e7b45291d68abbe15387b4c1892ed9e677b90ac
if ! digest_ok "$ids" "$digest"; then
    mkdir -p "$CACHE/macbench"
    [[ ! -d "$ids" ]] || die "Expected a file at $ids."
    fetch "$freq" ad0b5eac2e21c3e79fec0a35472c3db936a4771faa6681928bff1d40b9ea146a \
        "https://raw.githubusercontent.com/Liquid4All/lfm3-metal/$rev/token_freq_mix.npy" "1 MB"
    python3 -IB - "$ROOT/wide" "$CACHE/$freq" "$RUN/24576.ids" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import vocab
vocab.COUNT = 24576
Path(sys.argv[3]).write_bytes(vocab.select(Path(sys.argv[2]).read_bytes()))
PY
    digest_ok "$RUN/24576.ids" "$digest" || die "Unexpected DFlash2 vocabulary checksum."
    mv -f "$RUN/24576.ids" "$ids"
fi
echo "Verified llama.cpp, LFM3-1.7B, DFlash2 and 24576.ids"
