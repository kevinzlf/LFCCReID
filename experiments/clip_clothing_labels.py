#!/usr/bin/env python3
"""Can CLIP recover clothing identities without any clothing annotation?

DeepChange ships no clothing labels, but its filenames encode camera and date, and
frames shot on the same day in the same outfit are a reliable proxy.  If a CLIP
embedding clusters those same-day groups together, then CLIP is a substitute for
datasets whose metadata is absent, which is the case that matters in deployment.

Reported: the fraction of same-(identity, date) image pairs that CLIP also places in
one cluster, against the chance level of the same clustering.
"""
from __future__ import annotations
import argparse, collections, re
from pathlib import Path
import numpy as np, torch

PAT = re.compile(r'^p(\d+)_c(\d+)_(\d{8})_(\d{6})_\d+_bbox')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(Path.home() / 'datasets/reid/raws/DeepChange'))
    ap.add_argument('--clip', default=str(Path.home() / 'assets/clip/ViT-B-32.pt'))
    ap.add_argument('--ids', type=int, default=120, help='identities to sample')
    ap.add_argument('--per-id', type=int, default=24)
    ap.add_argument('--k', type=int, default=0, help='clusters per identity; 0 = number of days')
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()
    root = Path(args.root)

    rows = []
    for line in (root/'train-set-bbox.txt').read_text().splitlines():
        n = line.split(',')[0]; m = PAT.match(n)
        if m: rows.append((str(root/'train-set'/n), int(m.group(1)), m.group(3)))
    by = collections.defaultdict(list)
    for r in rows: by[r[1]].append(r)
    rng = np.random.default_rng(0)
    pick = rng.choice(sorted(by), min(args.ids, len(by)), replace=False)
    samples = []
    for pid in pick:
        items = by[pid]
        rng.shuffle(items)
        samples += items[:args.per_id]
    y = np.array([s[1] for s in samples]); day = np.array([s[2] for s in samples])
    print(f'[data] {len(samples)} images, {len(set(y))} identities', flush=True)

    import clip
    dev = torch.device(f'cuda:{args.gpu}')
    model, preprocess = clip.load(args.clip, device=dev)
    model.eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(samples), 64):
            batch = [preprocess(__import__('PIL.Image', fromlist=['Image']).open(s[0]).convert('RGB'))
                     for s in samples[i:i+64]]
            x = torch.stack(batch).to(dev)
            f = model.encode_image(x)
            feats.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
    F = np.concatenate(feats)

    def kmeans(X, k, iters=40, seed=0):
        rng = np.random.default_rng(seed); k = min(k, len(X))
        C = X[rng.choice(len(X), k, replace=False)]
        for _ in range(iters):
            a = (X @ C.T).argmax(1)
            s = np.zeros((k, X.shape[1]), dtype=np.float64); np.add.at(s, a, X)
            c = np.bincount(a, minlength=k).astype(np.float64)
            newC = s / np.maximum(c, 1e-12)[:, None]
            if (c == 0).any(): newC[c == 0] = C[c == 0]
            newC /= (np.linalg.norm(newC, axis=1, keepdims=True) + 1e-12)
            if np.allclose(newC, C, atol=1e-6): C = newC; break
            C = newC
        return a

    lab = np.zeros(len(samples), dtype=int); off = 0
    for pid in np.unique(y):
        idx = np.where(y == pid)[0]
        k = args.k if args.k else max(2, len({day[i] for i in idx}))
        a = kmeans(F[idx], k, seed=0)
        lab[idx] = a + off; off += k + 1

    def pair_agree(labels):
        same = tot = 0
        for pid in np.unique(y):
            idx = np.where(y == pid)[0]
            for i in range(len(idx)):
                for j in range(i+1, len(idx)):
                    if day[idx[i]] == day[idx[j]]:
                        tot += 1; same += int(labels[idx[i]] == labels[idx[j]])
        return same/max(tot,1), tot
    frac, n = pair_agree(lab)
    # chance: cluster labels permuted within each identity
    chance = []
    for _ in range(5):
        p = lab.copy()
        for pid in np.unique(y):
            idx = np.where(y == pid)[0]; rng.shuffle(p[idx])
        chance.append(pair_agree(p)[0])
    print(f'[result] same-day pairs {n}: CLIP clusters them together {frac*100:.1f}% '
          f'(chance {np.mean(chance)*100:.1f}%)', flush=True)

if __name__ == '__main__':
    main()
