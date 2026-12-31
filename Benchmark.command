#!/bin/bash
# A Finder launch and a terminal invocation use the same public benchmark.
set -eu
umask 077
unset CDPATH
# Import the bundled client while resolving --send paths from the caller's directory.
root=$(cd -- "$(dirname "$0")" && pwd -P)
if [[ $(uname -s) != Darwin ]]; then
    echo "Volna Mac Benchmark needs macOS on Apple silicon." >&2
    exit 1
fi
for py in /usr/bin/python3 /opt/homebrew/bin/python3 "$(command -v python3 || true)"; do
    if [[ -x "$py" ]] && /usr/bin/arch -arm64 "$py" -I -B -c 'import sys,platform; sys.exit(sys.version_info < (3,9) or platform.machine()!="arm64")' 2>/dev/null; then
        exec /usr/bin/arch -arm64 "$py" -I -B -u -c 'import sys; sys.path.insert(0, sys.argv.pop(1)); from macbench.cli import main; sys.exit(main())' "$root" "$@"
    fi
done
echo "Install Apple Command Line Tools with xcode-select --install and use native Python 3.9 or later." >&2
exit 1
