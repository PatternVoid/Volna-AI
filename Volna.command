#!/bin/bash
# Start a local text session with a native, isolated Python interpreter.
set -eu
umask 077
unset CDPATH
root=$(cd -- "$(dirname "$0")" && pwd -P)
if [[ ! -f "$root/public_cli/chat.py" && -f "$root/chat.py" ]]; then
    root=$(cd -- "$root/.." && pwd -P)
fi
if [[ $(uname -s) != Darwin ]]; then
    echo "Volna.command needs macOS on Apple silicon." >&2
    exit 1
fi
for py in /usr/bin/python3 /opt/homebrew/bin/python3 "$(command -v python3 || true)"; do
    if [[ -x "$py" ]] && /usr/bin/arch -arm64 "$py" -I -B -c 'import sys,platform; sys.exit(sys.version_info < (3,9) or platform.machine()!="arm64")' 2>/dev/null; then
        exec /usr/bin/arch -arm64 "$py" -I -B -u "$root/public_cli/chat.py" "$@"
    fi
done
echo "Use a native Terminal, /bin/bash Volna.command, and Python 3.9+. Install Apple Command Line Tools with xcode-select --install." >&2
exit 1
