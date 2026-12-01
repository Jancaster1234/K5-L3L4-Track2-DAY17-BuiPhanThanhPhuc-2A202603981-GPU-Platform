#!/usr/bin/env bash
# Section 1 · replay the optimisation history on a GPU, one commit at a time.
#
# Every commit whose subject is "S1: <tag>" changes exactly one thing in lab/s1/pipeline.py.
# This script checks out THAT commit's pipeline.py, runs the frozen bench with --tag <tag>,
# and restores the working tree afterwards, so each bench_<tag>.json is produced by the code
# committed under the same tag (bench.json also records the pipeline.py hash).
#
#   bash submission/s1/bench_steps.sh baseline     # baseline bench + profile (read it first!)
#   bash submission/s1/bench_steps.sh all          # every "S1: <tag>" commit, oldest first
#   bash submission/s1/bench_steps.sh <tag> ...    # only the listed tags
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
PY=${PYTHON:-python}
FILE=lab/s1/pipeline.py

restore() { git checkout -q HEAD -- "$FILE"; }
trap restore EXIT

# "S1: <tag>" commits that touched pipeline.py, oldest first: "<sha> <tag>"
mapfile -t STEPS < <(git log --reverse --format='%H %s' -- "$FILE" | sed -n 's/^\([0-9a-f]\{40\}\) S1: \(.*\)$/\1 \2/p')
[ ${#STEPS[@]} -gt 0 ] || { echo "no 'S1: <tag>' commits found"; exit 1; }
FIRST=${STEPS[0]%% *}

run_tag() {   # <sha> <tag>
  echo; echo "=== $2  (pipeline.py from ${1:0:8}) ==="
  git checkout -q "$1" -- "$FILE"
  $PY run.py s1 bench --tag "$2"
  # where a (fp32, baseline-shaped) train step spends its time with this tag's loader
  if [ "$2" = baseline ]; then $PY run.py s1 profile --tag "$2"; else $PY run.py s1 profile --tag "$2" | tail -4; fi
}

want=("$@"); [ ${#want[@]} -gt 0 ] || want=(all)
for w in "${want[@]}"; do
  if [ "$w" = baseline ]; then
    run_tag "$(git rev-parse "$FIRST^")" baseline
    continue
  fi
  for s in "${STEPS[@]}"; do
    sha=${s%% *}; tag=${s#* }
    if [ "$w" = all ] || [ "$w" = "$tag" ]; then run_tag "$sha" "$tag"; fi
  done
done
restore
$PY run.py s1 report
