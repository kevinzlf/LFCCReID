#!/usr/bin/env python3
"""Does the refinement help on general Re-ID, where clothing does not change?

Market-1501 is the reference benchmark for the appearance-only setting: a person
wears the same clothes, and the nuisance factor is pose and viewpoint. If the
refinement gains there too, its mechanism is not specific to cloth change.

Trains a ResNet-50 with the same recipe used for PRCC and LTCC, then dumps query
and gallery features for quick_eval.

    python experiments/market_experiment.py --epochs 60 --gpu 0
"""
from __future__ import annotations

import argparse, json, math, re, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "experiments"))
from iareid.data import Sample                       # noqa: E402
from train_prcc_appearance import ReIDNet, build_transforms, batch_hard_triplet  # noqa: E402

PAT = re.compile(r'^(-?\d+)_c(\d+)')

def index(root: Path, sub: str):
    out = []
    for p in sorted((root / sub).iterdir()):
        m = PAT.match(p.name)
        if m and p.suffix == '.jpg':
            out.append(Sample(path=str(p), pid=int(m.group(1)), cam=int(m.group(2)), cloth=0))
    return out

class Imgs(torch.utils.data.Dataset):
    def __init__(self, samples, tf): self.s, self.tf = samples, tf
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        from PIL import Image
        s = self.s[i]
        return self.tf(Image.open(s.path).convert('RGB')), s.pid, i

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(Path.home() / 'datasets/reid/raws/Market-1501-v15.09.15'))
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results/market')
    args = ap.parse_args()
    root = Path(args.root); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tr = index(root, 'bounding_box_train')
    q = index(root, 'query')
    g = index(root, 'bounding_box_test')
    pids = sorted({s.pid for s in tr if s.pid >= 0})
    remap = {p: i for i, p in enumerate(pids)}
    # Sample is a frozen dataclass, so rebuild rather than mutate
    tr = [Sample(path=s.path, pid=remap[s.pid], cam=s.cam, cloth=0) for s in tr]
    print(f"[market] train {len(tr)} ({len(pids)} ids), query {len(q)}, gallery {len(g)}", flush=True)

    dev = torch.device(f'cuda:{args.gpu}')
    model = ReIDNet(len(pids), dim=2048).to(dev)
    train_tf, test_tf = build_transforms()
    dl = DataLoader(Imgs(tr, train_tf), batch_size=args.batch, shuffle=True,
                    num_workers=8, drop_last=True, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=5e-4)
    warm = 10
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e+1)/max(1, warm) if e < warm else
        0.5*(1+math.cos(math.pi*(e-warm)/max(1, args.epochs-warm))))
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(1, args.epochs+1):
        model.train(); t0 = time.time(); tot = 0.0
        for img, y, _ in dl:
            img, y = img.to(dev), y.to(dev)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                f, logit = model(img)
                loss = ce(logit, y) + batch_hard_triplet(f, y, margin=0.3)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        sch.step()
        print(f"epoch {ep:3d} loss {tot/len(dl):.4f} {time.time()-t0:.1f}s "
              f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)

    torch.save(model.state_dict(), out / 'last.pth')
    model.eval()
    @torch.no_grad()
    def feats(items, tag):
        res, idx = [], []
        for i in range(0, len(items), 96):
            chunk = items[i:i+96]
            im = torch.stack([test_tf(__import__('PIL.Image', fromlist=['Image']).open(s.path).convert('RGB')) for s in chunk]).to(dev)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                f, _ = model(im)
            res.append(F.normalize(f.float(), dim=1).cpu().numpy())
        return np.concatenate(res)
    Fq, Fg = feats(q, 'query'), feats(g, 'gallery')
    np.savez_compressed(out / 'market.npz', feat_q=Fq, feat_g=Fg,
                        q_pid=np.array([s.pid for s in q]), g_pid=np.array([s.pid for s in g]),
                        q_cam=np.array([s.cam for s in q]), g_cam=np.array([s.cam for s in g]))
    print(f"[dump] {out/'market.npz'} q{Fq.shape} g{Fg.shape}", flush=True)

if __name__ == '__main__':
    main()
