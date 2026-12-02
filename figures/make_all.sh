#!/usr/bin/env bash
# Regenerate the README figures (PNG + PDF) into figures/. Needs numpy + matplotlib (requirements.txt).
# Run from anywhere:  bash figures/make_all.sh      (set FIG_OUT=<dir> to write somewhere else)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
for f in fig0_maneuvers fig1_geodesics fig4_sensor_noise; do
  $PY "$f.py"
done
