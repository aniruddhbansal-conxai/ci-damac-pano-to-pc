#!/usr/bin/env bash
# Phase 1 + Phase 2 of past_overall_plan.md on one capture, each step logged; stops at the first failure.
# usage: bash tools/run_pipeline.sh data/T243_9Mjc534HGfP outputs/T243
set -euo pipefail
D=$1; O=$2
PY=/home/abansal/miniconda3/envs/pano-pc/bin/python
cd "$(dirname "$0")/.."
mkdir -p "$O/phase1" "$O/logs"
# Independence guard: Matterport raycasts are for evaluation only; pipeline code must never read them
if grep -lE "raycast|getWorldPositionData" panopc/*.py scripts/p[12]_*.py 2>/dev/null; then
  echo "ERROR: pipeline code refers to Matterport raycasts (evaluation-only data)"; exit 1; fi
export OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=${GPU:-0}
# START=<step name> skips the steps before it (e.g. START=p2_depth)
started=${START:+0}; started=${started:-1}
step() { local n=$1; shift
  if [ "$started" = 0 ]; then if [ "$n" = "$START" ]; then started=1; else echo "skip $n"; return; fi; fi
  echo "[$(date +%T)] start $n"; local t=$SECONDS
  "$PY" "$@" > "$O/logs/$n.log" 2>&1 || { echo "[$(date +%T)] FAIL $n"; tail -20 "$O/logs/$n.log"; exit 1; }
  echo "[$(date +%T)] done $n ($((SECONDS - t)) s)"; }
step p1_match     scripts/p1_match.py "$D" "$O/phase1"
step p1_calibrate scripts/p1_calibrate.py "$D" "$O/phase1"
step p1_checks    scripts/p1_checks.py "$D" "$O/phase1"
step p2_sparse    scripts/p2_sparse.py "$D" "$O"
step p2_depth     scripts/p2_depth.py "$D" "$O" --batch 10
step p2_scale     scripts/p2_scale.py "$D" "$O"
step p2_dense     scripts/p2_dense.py "$D" "$O" --max-tol 0.10 --min-angle 5
step p2_dense_t06 scripts/p2_dense.py "$D" "$O" --max-tol 0.06 --min-angle 5 --out dense_t06 --no-mesh
step p2_render    scripts/p2_render.py "$O" dense
echo "[$(date +%T)] all done"
