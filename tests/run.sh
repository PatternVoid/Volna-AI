#!/bin/bash
# Offline checks for the public client, reports and speculative tree.
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/volna-test.XXXXXXXX")
trap 'rm -f "$tmp"/{arbor,branch_policy,tree_shape,tree_verify}; rmdir "$tmp"' EXIT
python3 -B -m unittest discover -s tests
python3 -I -B public_cli/test_chat.py
python3 -I -B public_cli/test_tools.py
python3 -B benchmarks/test_matrix.py
python3 -I -B benchmarks/test_explorer.py
python3 -I -B benchmarks/xeon/test_results.py
for test in arbor branch_policy tree_shape tree_verify; do
    "${CXX:-c++}" -std=c++17 -O2 "tests/$test.cpp" -o "$tmp/$test"
    "$tmp/$test"
done
