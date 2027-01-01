#!/usr/bin/env bash
# Phase 5.2: run Phase 2 on every half listed in outputs/<cap>_splits/splits.json.
# usage: bash scripts/p5_build.sh outputs/T243_splits [parallel=2]
set -u
SPL=$1; PAR=${2:-2}
PY=/home/rraj/miniconda/envs/pano-pc/bin/python
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6

build() {  # $1 data dir, $2 out dir
  local d=$1 o=$2 log=$2/build.log
  if [ -f "$o/phase2/dense/dense.json" ] && [ -f "$o/phase2/dense_t06/dense.json" ]; then echo "skip $o"; return; fi
  {
    $PY scripts/p2_sparse.py "$d" "$o" &&
    $PY scripts/p2_scale.py "$d" "$o" &&
    $PY scripts/p2_dense.py "$d" "$o" --max-tol 0.10 --min-angle 5 &&
    $PY scripts/p2_dense.py "$d" "$o" --max-tol 0.06 --min-angle 5 --out dense_t06 --no-mesh
  } > "$log" 2>&1 && echo "done $o" || { echo "FAIL $o"; grep -v Warning "$log" | tail -5; }
}
export -f build; export PY

$PY -c "
import json, sys
m = json.load(open('$SPL/splits.json'))
seen = set()
for r in m:
    for h in ('A', 'B'):
        k = (r[h]['data'], r[h]['out'])
        if k not in seen:
            seen.add(k); print(*k)
" | xargs -P "$PAR" -n 2 bash -c 'build "$0" "$1"'
