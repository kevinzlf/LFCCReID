#!/usr/bin/env bash
# Ablation driver: each variant is a config diff, never an edit of the code path.
set -euo pipefail
OUT="${OUT:-results/abl}"
VARIANTS=(
  "mean_only"            # Sigma = 0
  "learned_cov"          # full method
  "random_cov"           # matched random covariance (the key control)
  "no_intervals"         # symmetric Gaussian
  "no_gate"              # intervals, but r(x) == 1
  "soft_gate"
  "hard_abstain"
  "teacher_implicit"
  "teacher_3dinvar"
)
for v in "${VARIANTS[@]}"; do
  echo "[ablation] $v  -> $OUT/$v.json  (implement as a config override)"
  # python -m iareid.train --config "configs/abl_$v.yaml" --out "$OUT/$v"
done
echo "See docs/experiment_design.md section 6 for what each variant must show."
