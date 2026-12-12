#!/usr/bin/env bash
# End-to-end driver for the IASG experiment matrix.
# Usage: bash scripts/run_all.sh [gpus]
set -euo pipefail

GPUS="${1:-0,1,2,3}"
ROOT="${ROOT:-$HOME/datasets/reid/raws}"
OUT="${OUT:-runs}"
CONFIG="${CONFIG:-configs/prcc.yaml}"

echo "== environment =="
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

echo "== sanity tests =="
python3 tests/test_core.py

echo "== dataset presence =="
python3 scripts/download_datasets.py --dataset prcc --verify --root "$ROOT" || true
python3 scripts/download_datasets.py --dataset ltcc --verify --root "$ROOT" || true

echo "== index the splits before touching the GPU =="
for ds in PRCC LTCC; do
  python3 tools/build_index.py --root "$ROOT/$ds" --split test --preset "$(echo $ds | tr A-Z a-z)" \
    --out "$OUT/index/${ds}_test.json" || true
done

echo "== training (5 seeds x 4 datasets, 4 GPUs round-robin) =="
echo "This skeleton does not launch runs automatically: wire iareid/train.py to your"
echo "dataset first (see README 'Status'), then replace this block with the loop:"
cat <<EOF
for seed in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=\$GPUS python -m iareid.train --config $CONFIG --seed \$seed --out $OUT
done
EOF

echo "== evaluation =="
# python -m iareid.eval --dump "$OUT/prcc_cc.npz" --out "$OUT/prcc_cc.json"
echo "done"
