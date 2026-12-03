#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_CONFIG_DIR="$PWD/.ultralytics"
mkdir -p logs cache examples
python=/mnt/proj/progdtd_wcs_pilot/.venv/bin/python
case "${1:-audit}" in
 audit) "$python" audit.py >> logs/audit.log 2>&1 ;;
 smoke|val|test) task=$1; shift; "$python" -u allocation.py "$task" "$@" >>"logs/$task.log" 2>&1 ;;
 *) exit 2 ;;
esac
