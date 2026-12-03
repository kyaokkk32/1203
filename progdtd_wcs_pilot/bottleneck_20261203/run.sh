#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$PWD/.ultralytics"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
mkdir -p logs
exec 9>logs/run.lock
flock -n 9
python=/mnt/proj/progdtd_wcs_pilot/.venv/bin/python
"$python" verify_manifest.py >>logs/audit.log 2>&1
"$python" audit.py >>logs/audit.log 2>&1
if [[ $# -eq 0 ]]; then set -- all; fi
for stage in "$@"; do
    "$python" -u experiment.py "$stage" >>logs/experiment.log 2>&1
done
