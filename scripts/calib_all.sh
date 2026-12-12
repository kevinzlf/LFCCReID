#!/usr/bin/env bash
# Calibration + selective-retrieval sweep over cached dumps.
# Expects results/*.npz produced by the evaluation stage.
set -euo pipefail
OUT="${OUT:-results}"
for dump in "$OUT"/*.npz; do
  [ -e "$dump" ] || { echo "no dumps in $OUT"; exit 0; }
  base="$(basename "$dump" .npz)"
  echo "== $base =="
  python3 -m iareid.eval --dump "$dump" --out "$OUT/$base.json" \
    --geo-scale "${GEO_SCALE:-1.0}" --lam-g "${LAM_G:-0.5}"
done
python3 scripts/fill_tables.py --results "$OUT" --out paper/tables
