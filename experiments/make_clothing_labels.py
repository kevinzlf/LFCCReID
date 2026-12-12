#!/usr/bin/env python3
"""Derive clothing pseudo-labels for DeepChange from colour histograms.

Measured against the (identity, date) proxy the colour descriptor reaches cluster
purity 0.805, above DINOv3 (0.785) and CLIP (0.714), and it needs no model. The
labels are only used as a training signal for the clothing branch of an encoder that
expects clothing identities; they are never used at evaluation time.
"""
from __future__ import annotations
import argparse, collections, json, re
from pathlib import Path
import numpy as np
from PIL import Image

PAT = re.compile(r'^p(\d+)_c(\d+)_(\d{8})_')

def desc(p):
    a = np.asarray(Image.open(p).convert('RGB').resize((24, 48)), dtype=np.float32) / 255.0
    h, _ = np.histogramdd(a[12:32].reshape(-1, 3), bins=(6, 6, 6), range=((0, 1),) * 3)
    v = h.flatten(); v = v / (v.sum() + 1e-9)
    return np.sqrt(v)          # Hellinger: Euclidean k-means on this is Bhattacharyya

def km(X, k, iters=30, seed=0):
    r = np.random.default_rng(seed); k = min(k, len(X))
    C = X[r.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        for j in range(k):
            if (a == j).any(): C[j] = X[a == j].mean(0)
    return a

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(Path.home() / 'datasets/reid/raws/DeepChange'))
    ap.add_argument('--split', default='train-set')
    ap.add_argument('--out', default='results/journal/deepchange_clothing_labels.json')
    args = ap.parse_args()
    root = Path(args.root)

    rows = []
    for line in (root / f'{args.split}-bbox.txt').read_text().splitlines():
        n = line.split(',')[0]; m = PAT.match(n)
        if m: rows.append((n, int(m.group(1)), m.group(3)))
    by = collections.defaultdict(list)
    for r in rows: by[r[1]].append(r)
    print(f'[{args.split}] {len(rows)} images, {len(by)} identities', flush=True)

    label = {}
    next_id = 0
    for pid in sorted(by):
        items = by[pid]
        X = np.stack([desc(root / args.split / n) for n, _, _ in items])
        k = max(1, len({d for _, _, d in items}))
        a = km(X, k, seed=0)
        base = next_id; next_id += int(a.max()) + 1
        for (n, _, _), j in zip(items, a):
            label[n] = base + int(j)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(label))
    sizes = collections.Counter(label.values())
    print(f'[labels] {len(set(label.values()))} clothing identities over {len(label)} images; '
          f'mean group size {np.mean(list(sizes.values())):.1f}', flush=True)
    print(f'[dump] {out}', flush=True)

if __name__ == '__main__':
    main()
