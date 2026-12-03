#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export YOLO_CONFIG_DIR="$PWD/.ultralytics"
python=/mnt/proj/progdtd_wcs_pilot/.venv/bin/python
mkdir -p logs
stage() {
    local task=$1
    shift
    flock "logs/$task.lock" "$python" -u pipeline.py "$task" "$@" >>"logs/$task.log" 2>&1
}
audit() {
    if [[ ! -x "$(find tools/imageio_ffmpeg/binaries -maxdepth 1 -type f -name 'ffmpeg-*' -print -quit 2>/dev/null)" ]]; then
        pip --disable-pip-version-check install --target "$PWD/tools" imageio-ffmpeg==0.8.2 >>logs/dependency.log 2>&1
    fi
    "$python" -u check.py >>logs/kodak.log 2>&1
    "$python" -u smoke.py >>logs/smoke.log 2>&1
}
case "${1:-all}" in
    all)
        audit
        (stage model-scout; stage prog-val; stage conventional-val) &
        classical_job=$!
        (stage space-scout; stage space-val) &
        spatial_job=$!
        wait "$classical_job"
        wait "$spatial_job"
        "$python" -u summary.py gate >>logs/report.log 2>&1
        stage freeze
        (stage prog-test; stage conventional-test) &
        classical_job=$!
        stage space-test &
        spatial_job=$!
        wait "$classical_job"
        wait "$spatial_job"
        "$python" -u summary.py report >>logs/report.log 2>&1
        "$python" -u examples_check.py >>logs/examples_check.log 2>&1
        ;;
    audit) audit ;;
    report) "$python" -u summary.py report >>logs/report.log 2>&1 ;;
    gate) "$python" -u summary.py gate >>logs/report.log 2>&1 ;;
    *) stage "$@" ;;
esac
