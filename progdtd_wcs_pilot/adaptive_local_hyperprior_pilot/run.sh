#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_CONFIG_DIR="$PWD/.ultralytics"
python=/mnt/proj/progdtd_wcs_pilot/.venv/bin/python
mkdir -p logs
stage() { local task=$1; shift; "$python" -u local_experiment.py "$task" "$@" >>"logs/$task.log" 2>&1; }
case "${1:-all}" in
  all)
    stage smoke
    stage select-smoke
    stage fixed_val
    stage select-val
    stage system_val
    "$python" -u local_report.py gate >>logs/report.log 2>&1
    stage fixed_test
    stage system_test
    "$python" -u local_report.py report >>logs/report.log 2>&1
    "$python" -u local_report.py verify >>logs/report.log 2>&1
    ;;
  gate|report|verify) "$python" -u local_report.py "$1" >>logs/report.log 2>&1 ;;
  *) stage "$@" ;;
esac
