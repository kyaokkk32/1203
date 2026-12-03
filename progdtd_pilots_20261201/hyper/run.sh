#!/bin/bash
set -euo pipefail
cd /mnt/proj/progdtd_pilots_20261201/hyper
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
PY=/mnt/proj/progdtd/.venv/bin/python
"$PY" hyper_pilot.py train --steps 240
"$PY" hyper_pilot.py eval --splits val vtest kodak roi
"$PY" hyper_pilot.py eval --tuned --splits val vtest kodak roi
"$PY" analyze.py

