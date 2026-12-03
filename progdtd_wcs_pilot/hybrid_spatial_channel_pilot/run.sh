#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_CONFIG_DIR="$PWD/.ultralytics"
python=/mnt/proj/progdtd_wcs_pilot/.venv/bin/python
mkdir -p logs
stage() {
    local task=$1
    shift
    "$python" -u experiment_h.py "$task" "$@" >>"logs/$task.log" 2>&1
}
case "${1:-all}" in
 all)
    stage smoke
    stage scout
    stage select-scout
    stage race
    stage race_extra
    stage select-race
    stage val
    "$python" -u hybrid_report.py gate >>logs/report.log 2>&1
    stage test
    "$python" -u hybrid_report.py report >>logs/report.log 2>&1
    "$python" -u verify_hybrid.py >>logs/verify.log 2>&1
    ;;
 verify) "$python" -u verify_hybrid.py >>logs/verify.log 2>&1 ;;
 gate|report) "$python" -u hybrid_report.py "$1" >>logs/report.log 2>&1 ;;
 *) stage "$@" ;;
esac
