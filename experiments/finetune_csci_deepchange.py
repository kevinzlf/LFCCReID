#!/usr/bin/env python3
"""Fine-tune the CSCI encoder on DeepChange, without its clothing machinery.

CSCI's training objective needs clothing identities, which DeepChange does not have.
What we can do is keep the pretrained representation and adapt it to the target
domain with a plain identity head, so that the question "does adaptation fix the
separability" is answered without inventing clothing labels.

The backbone and its weights are theirs; only the head and the optimiser are ours.
"""
from __future__ import annotations
import argparse, math, os, re, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from train_prcc_appearance import batch_hard_triplet

C = Path.home() / 'assets/CSCI'
PAT = re.compile(r'^p(\d+)_c(\d+)')

def build(num_classes=150, cloth_num=300, extra_dim=768):
    sys.path.insert(0, str(C/'stubs')); sys.path.insert(0, str(C))
    os.chdir(C)
    from config import cfg
    from model import build_model
    cfg.merge_from_file(str(C/'configs/prcc_eva02_l_cloth.yml'))
    cfg.MODEL.PRETRAIN = False
    cfg.MODEL.NAME = 'eva02_img_extra_token'
    cfg.MODEL.EXTRA_DIM = extra_dim
    m = build_model(cfg, 150, 300)
    sd = torch.load(str(Path.home() / 'assets/ckpt/prcc_csci.pth'), map_location='cpu', weights_only=True)
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    res = m.load_state_dict(sd, strict=False)
    assert not res.missing_keys and not res.unexpected_keys, res
    return m

class DC(Dataset):
    def __init__(self, root, split, tf, cloth_labels=None, limit=0):
        self.root = Path(root); self.tf = tf; self.items = []
        for line in (self.root / f'{split}-bbox.txt').read_text().splitlines():
            n = line.split(',')[0]
            m = PAT.match(n)
            if m:
                c = cloth_labels.get(n, 0) if cloth_labels else 0
                self.items.append((str(self.root / split / n), int(m.group(1)), int(c)))
        if limit: self.items = self.items[:limit]
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        from PIL import Image
        p, y, c = self.items[i]
        return self.tf(Image.open(p).convert('RGB')), y, c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(Path.home() / 'datasets/reid/raws/DeepChange'))
    ap.add_argument('--train-split', default='train-set')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--clothing-labels', default='')
    ap.add_argument('--out', default='results/csci_deepchange')
    args = ap.parse_args()
    # build() chdirs into the CSCI repo, so resolve this before it runs
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(f'cuda:{args.gpu}')

    import torchvision.transforms as T
    train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.7, 1.0)),
                          T.RandomHorizontalFlip(), T.ToTensor(),
                          T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
                          T.RandomErasing(p=0.5)])
    import json
    cloth = None
    if args.clothing_labels:
        cloth = json.loads(Path(args.clothing_labels).read_text())
        print(f'[clothing] {len(set(cloth.values()))} pseudo clothing identities', flush=True)
    ds = DC(args.root, args.train_split, train_tf, cloth, args.limit)
    pids = sorted({y for _, y, _ in ds.items}); remap = {p:i for i,p in enumerate(pids)}
    ds.items = [(p, remap[y], c) for p, y, c in ds.items]
    print(f'[data] {len(ds)} images, {len(pids)} identities', flush=True)

    model = build(num_classes=len(pids), cloth_num=len(set(cloth.values())) if cloth else 1)
    # CSCI's forward applies its own classifier (150 PRCC identities) and, in train
    # mode, returns (logits, [identity_feature, feature]).  Replacing the head keeps
    # that contract and points it at the DeepChange identities.
    model.head = nn.Linear(1024, len(pids))
    model = model.to(dev)
    head = model.head
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=8,
                    drop_last=True, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    warm = max(1, args.epochs // 10)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e+1)/warm if e < warm else
        0.5*(1+math.cos(math.pi*(e-warm)/max(1, args.epochs-warm))))
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler()
    for ep in range(1, args.epochs+1):
        model.train(); head.train(); t0 = time.time(); tot = 0.0; correct = 0; seen = 0
        for img, y, cid in dl:
            img, y = img.to(dev, non_blocking=True), y.to(dev)
            cid = cid.to(dev)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                # train mode returns [logits, identity_feature, cloth_feature,
                # extra_feature, disentangle_loss]; only the first two are used here
                # CSCI's contract: (id_logits, id_feature, colour_out, colour_feat,
                # disentangle_loss).  The clothing identity steers the internal
                # disentanglement, which is the loss in the last slot.
                res = model(img, cid)
                logit, f, dist_loss = res[0], res[1], res[4]
                loss = (ce(logit, y)
                        + batch_hard_triplet(F.normalize(f.float(), dim=1), y, margin=0.3)
                        + dist_loss)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += float(loss); correct += int((logit.argmax(1) == y).sum()); seen += len(y)
        sch.step()
        print(f'epoch {ep:3d} loss {tot/len(dl):.4f} acc {correct/seen*100:5.2f}% '
              f'{time.time()-t0:6.1f}s', flush=True)
        torch.save(model.state_dict(), out/'last.pth')

if __name__ == '__main__':
    main()
