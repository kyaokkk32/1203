#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_CONFIG_DIR="$PWD/.ultralytics"
mkdir -p logs cache examples figures
python=/mnt/proj/progdtd_wcs_pilot/.venv/bin/python
task=${1:-audit}
if [[ $# -gt 0 ]]; then shift; fi
case "$task" in
  all) exec ./reproduce.sh ;;
  audit) "$python" audit.py >>logs/audit.log 2>&1 ;;
  smoke|val|test) "$python" -u allocation.py "$task" "$@" >>"logs/$task.log" 2>&1 ;;
  freeze) "$python" expanded_pool.py freeze >>logs/expanded_freeze.log 2>&1 ;;
  external) "$python" -u external_eval.py "$@" >>logs/external.log 2>&1 ;;
  verify) "$python" verify.py >>logs/verify.log 2>&1 ;;
  report)
    "$python" cumulative_accounting.py >>logs/final_report.log 2>&1
    "$python" final_report.py >>logs/final_report.log 2>&1
    "$python" present_results.py >>logs/final_report.log 2>&1
    ;;
  *) exit 2 ;;
esac
