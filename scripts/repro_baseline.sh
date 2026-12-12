#!/usr/bin/env bash
# Reproduce a published baseline before trusting any comparison against it.
#
# Gate 0 (criterion, fixed in advance):
#   DIFFER on PRCC-CC  : mAP 64.7 +/- 0.5, R1 68.5 +/- 0.5
#   CSCI   on PRCC-CC  : mAP 62.3 +/- 0.5, R1 66.5 +/- 0.5
# If a number misses its window we stop and debug the protocol (split files,
# preprocessing, colour profile, checkpoint variant) instead of reporting a
# "baseline" that is really our own bug.
#
# Usage:
#   bash scripts/repro_baseline.sh differ
#   bash scripts/repro_baseline.sh csci
set -euo pipefail

WHICH="${1:-differ}"
PY="${PY:-$HOME/anaconda3/bin/python}"
ROOT="${ROOT:-$HOME/datasets/reid/raws}"
LOG_DIR="${LOG_DIR:-$HOME/kcodes/iareid/results/repro}"
mkdir -p "$LOG_DIR"

fail() { echo "[GATE FAIL] $*" >&2; exit 1; }

check_weights() {
  local w="$1" min_bytes="$2"
  [ -f "$w" ] || fail "weight file missing: $w"
  local sz
  sz=$(stat -c %s "$w")
  [ "$sz" -ge "$min_bytes" ] || fail "weight file too small: $sz bytes (expected >= $min_bytes) -- download truncated?"
  echo "[ok] weight $w ($((sz / 1000000)) MB)"
}

case "$WHICH" in
  differ)
    # ---- gate 1: static legality -------------------------------------------
    W="$HOME/assets/ckpt/differ/eva02_l_bio_best.pth"
    CFG="$HOME/assets/ckpt/differ/config.yml"
    check_weights "$W" 100000000
    [ -f "$CFG" ] || fail "config missing: $CFG"

    # the loader expects <root>/prcc/rgb/{train,val,test}
    [ -d "$ROOT/prcc/rgb/test" ] || fail "dataset layout: $ROOT/prcc/rgb/test not found"

    # ---- gate 3: run and parse --------------------------------------------
    OUT="$LOG_DIR/differ_prcc.log"
    echo "[run] DIFFER on PRCC (this prints the official protocol numbers)"
    ( cd "$HOME/assets/DIFFER" && CUDA_VISIBLE_DEVICES="${GPU:-0}" timeout 3600 \
      "$PY" -m torch.distributed.launch --nproc_per_node=1 --master_port=6673 test.py \
      --config_file "$CFG" TEST.WEIGHT "$W" DATA.ROOT "$ROOT" ) 2>&1 | tee "$OUT"

    "$PY" - "$OUT" <<'PYEOF'
import re, sys
text = open(sys.argv[1], errors="ignore").read()
nums = [float(x) for x in re.findall(r"mAP[:= ]+([0-9.]+)", text, re.I)]
if not nums:
    print("[GATE FAIL] no mAP found in the log -- the run did not evaluate"); raise SystemExit(2)
m = nums[-1] * (100 if nums[-1] <= 1.0 else 1)
print(f"[gate] DIFFER PRCC-CC mAP = {m:.1f}  (target 64.7 +/- 0.5)")
print("[GATE PASS]" if abs(m - 64.7) <= 0.5 else "[GATE FAIL] outside window -- debug the protocol")
raise SystemExit(0 if abs(m - 64.7) <= 0.5 else 1)
PYEOF
    ;;

  csci)
    W="$HOME/assets/ckpt/prcc_csci.pth"
    CFG="$HOME/assets/CSCI/configs/prcc_eva02_l_cloth.yml"
    check_weights "$W" 100000000
    [ -f "$CFG" ] || fail "config missing: $CFG"
    OUT="$LOG_DIR/csci_prcc.log"
    echo "[run] CSCI on PRCC"
    ( cd "$HOME/assets/CSCI" && PYTHONPATH=stubs:. CUDA_VISIBLE_DEVICES="${GPU:-0}" timeout 3600 \
      "$PY" test.py --config_file "$CFG" TEST.WEIGHT "$W" DATA.ROOT "$ROOT" ) 2>&1 | tee "$OUT"
    echo "[note] CSCI needs mmcv/mmengine; if this failed at import, use the"
    echo "       custom loader described in docs/baseline_repro.md instead."
    ;;

  *) fail "unknown target: $WHICH (use differ|csci)" ;;
esac
