#!/bin/bash
# Dedicated double-click launcher for the optional modified weights.
set -eu
unset CDPATH
root=$(cd -- "$(dirname "$0")" && pwd -P)
echo "Volna AI · Heretic changes model behavior and can reduce refusals."
echo "The first launch creates a separate verified model copy. Use Volna.command for stock weights."
exec /bin/bash "$root/Volna.command" --heretic "$@"
