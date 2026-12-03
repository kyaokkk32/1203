#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_CONFIG_DIR="$PWD/.ultralytics"
py=/mnt/proj/progdtd_wcs_pilot/.venv/bin/python
while [[ $(find cache/val -name '*.json' | wc -l) -lt 200 ]]; do sleep 30; done
"$py" expanded_pool.py freeze >> logs/expanded_freeze.log 2>&1
./run.sh test --limit 200 &
p1=$!
./run.sh test --offset 200 --limit 200 &
p2=$!
./run.sh test --offset 400 --limit 200 &
p3=$!
wait "$p1" "$p2" "$p3"
"$py" expanded_pool.py freeze >> logs/expanded_freeze.log 2>&1
"$py" report.py >> logs/report.log 2>&1
"$py" -u external_eval.py --limit 29 >>logs/external0.log 2>&1 &
p1=$!
"$py" -u external_eval.py --offset 29 --limit 29 >>logs/external1.log 2>&1 &
p2=$!
"$py" -u external_eval.py --offset 58 --limit 29 >>logs/external2.log 2>&1 &
p3=$!
wait "$p1" "$p2" "$p3"
