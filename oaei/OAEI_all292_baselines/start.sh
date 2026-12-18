#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
task=${1:?pass task mini, 303304, or g5}
method=${2:-M1}
py=${PYTHON_BIN:-/usr/bin/python3.12}
stages=(check prune coarse refine score)
if [[ "$method" == B7 ]]; then stages=(check refine score); fi
if [[ "$method" == B5 || "$method" == B6 ]]; then stages=(check retrieve refine score); fi
for stage in "${stages[@]}"; do
  "$py" -u experiment.py "$task" "$method" "$stage"
done
